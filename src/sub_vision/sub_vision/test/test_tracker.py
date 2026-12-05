import numpy as np
import pytest

from sub_vision.tracker import CONFIRMED, MAX_TRACKS, PropTracker

COVARIANCE = np.diag([0.04, 0.04, 0.04, 0.01])


def test_measurements_average_and_tighten():
    tracker = PropTracker()
    tracker.update(np.array([5.0, 0.0, -1.0, 0.1]), COVARIANCE, 0.0)
    track = tracker.update(np.array([5.2, 0.0, -1.0, 0.1]), COVARIANCE, 0.0)
    assert track.times_seen == 2
    np.testing.assert_allclose(track.mean, [5.1, 0.0, -1.0, 0.1], atol=0.01)
    assert track.covariance[0, 0] < COVARIANCE[0, 0]


def test_yaw_averages_across_the_wrap():
    tracker = PropTracker()
    tracker.update(np.array([5.0, 0.0, -1.0, np.pi - 0.05]), COVARIANCE, 0.0)
    track = tracker.update(np.array([5.0, 0.0, -1.0, -np.pi + 0.05]), COVARIANCE, 0.0)
    assert abs(abs(track.mean[3]) - np.pi) < 0.01


def test_a_far_measurement_starts_another_track():
    tracker = PropTracker()
    for _ in range(3):
        tracker.update(np.array([5.0, 0.0, -1.0, 0.0]), COVARIANCE, 0.0)
    other = tracker.update(np.array([15.0, 3.0, -1.0, 0.0]), COVARIANCE, 1.0)
    assert len(tracker.tracks) == 2 and other.times_seen == 1
    assert tracker.best(np.zeros(3)).mean[0] == pytest.approx(5.0)


def test_the_nearest_confirmed_track_wins_however_often_another_is_seen():
    tracker = PropTracker()
    far, near = np.array([15.0, 3.0, -1.0, 0.0]), np.array([3.0, 0.0, -1.0, 0.0])
    for _ in range(50):
        tracker.update(far, COVARIANCE, 0.0)
    for _ in range(CONFIRMED - 1):
        tracker.update(near, COVARIANCE, 0.0)
    assert tracker.best(np.zeros(3)).mean[0] == pytest.approx(15.0)
    tracker.update(near, COVARIANCE, 0.0)
    assert tracker.best(np.zeros(3)).mean[0] == pytest.approx(3.0)
    assert tracker.best(np.array([14.0, 3.0, -1.0])).mean[0] == pytest.approx(15.0)


def test_a_position_only_measurement_moves_position_but_cannot_start_a_track():
    tracker = PropTracker()
    assert tracker.update(np.array([5.0, 0.0, -1.0]), COVARIANCE[:3, :3], 0.0) is None
    tracker.update(np.array([5.0, 0.0, -1.0, 0.3]), COVARIANCE, 0.0)
    track = tracker.update(np.array([5.4, 0.0, -1.0]), COVARIANCE[:3, :3], 0.0)
    assert track.times_seen == 2 and 5.1 < track.mean[0] < 5.3
    assert track.mean[3] == pytest.approx(0.3, abs=0.05)


def test_an_old_estimate_accepts_a_larger_correction():
    tracker = PropTracker()
    tracker.update(np.array([5.0, 0.0, -1.0, 0.0]), COVARIANCE, 0.0)
    assert len(tracker.tracks) == 1
    tracker.update(np.array([6.5, 0.0, -1.0, 0.0]), COVARIANCE, 0.0)
    assert len(tracker.tracks) == 2
    tracker = PropTracker()
    tracker.update(np.array([5.0, 0.0, -1.0, 0.0]), COVARIANCE, 0.0)
    tracker.update(np.array([6.5, 0.0, -1.0, 0.0]), COVARIANCE, 600.0)
    assert len(tracker.tracks) == 1


def test_role_votes_add_up():
    tracker = PropTracker()
    tracker.update(np.array([5.0, 0.0, -1.0, 0.0]), COVARIANCE, 0.0, role_vote=0.8)
    track = tracker.update(np.array([5.0, 0.0, -1.0, 0.0]), COVARIANCE, 0.0, role_vote=-0.2)
    assert track.role_votes == pytest.approx(0.6)


def test_a_new_track_past_the_limit_drops_the_least_seen():
    tracker = PropTracker()
    for i in range(MAX_TRACKS):
        for _ in range(i + 2):
            tracker.update(np.array([5.0 + 10 * i, 0.0, -1.0, 0.0]), COVARIANCE, 0.0)
    tracker.update(np.array([-20.0, 0.0, -1.0, 0.0]), COVARIANCE, 1.0)
    assert len(tracker.tracks) == MAX_TRACKS
    assert sorted(t.times_seen for t in tracker.tracks) == [1, 3, 4, 5]  # the 2-seen track went
