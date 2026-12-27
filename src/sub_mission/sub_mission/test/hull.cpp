#include "hull.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "game.hpp"

namespace {

enum Axis : std::size_t { X, Y, Z, ROLL, PITCH, YAW };

using Coordinate = double Place::*;
constexpr std::array<Coordinate, 4> COORDINATES = {&Place::x, &Place::y, &Place::z, &Place::yaw};

constexpr double FULL_SPEED = 0.55;  // m/s, sub_control's limit
constexpr double CEILING = -0.5;     // m, sub_control's safety.min_depth
const double POLE = game_number("props.slalom.pole_diameter") / 2.0;
const double POLE_HEIGHT = game_number("props.slalom.pole_height");
const double POLE_SPACING = game_number("props.slalom.spacing");
const double GATE_LEG = game_number("props.gate.keypoints.upper_left.1");  // to its left
const double DIVIDER = game_number("props.gate.divider");
const double BOARD = game_number("props.torpedo_board.size") / 2.0;
const double CRATE = game_number("props.bins.opening") / 2.0;
const double PINGER = game_number("pinger.height") - game_number("pool.depth");
const double PIPES = game_number("obstacles.table.0.2");  // around the table, above its top

constexpr double FRAME_BOTTOM = 0.181;
constexpr double JAWS_BOTTOM = 0.191;  // of the open ones

void accelerate(double &velocity, const double wanted, const double most) {
    velocity += std::clamp(wanted - velocity, -most, most);
}

// The speed towards a target that is so far off.
double approach(const double distance, const double limit) { return std::clamp(1.2 * distance, -limit, limit); }

}  // namespace

Hull::Hull(const Scenario &scenario, const Props &props)
    : scenario_(scenario), props_(props), gate_(layout_of(scenario).gate) {
    const Place &start = scenario.errors.start;
    pose = reckoned_ = {start.x, start.y, wrap(start.yaw - scenario.turned), AFLOAT};
    estimate = target_ = {0.0, 0.0, 0.0, AFLOAT};
    mode_.fill(MotionSetpoint::POSITION);
    speed_.fill(1.0);
}

void Hull::obey(const MotionSetpoint &msg) {
    command_id_ = msg.id;
    const std::array<double *, 6> targets = {&target_.x, &target_.y, &target_.z, nullptr, nullptr, &target_.yaw};
    for (std::size_t axis = 0; axis < 6; ++axis) {
        if (msg.mode[axis] == MotionSetpoint::KEEP) {
            continue;
        }
        const bool position = msg.mode[axis] == MotionSetpoint::POSITION;
        mode_[axis] = msg.mode[axis];
        speed_[axis] = position && msg.speed > 0.0 ? msg.speed : 1.0;
        wanted_velocity_[axis] = msg.velocity[axis];
        if (position && targets[axis] != nullptr) {
            *targets[axis] = msg.position[axis];
        }
    }
    surfacing_ = msg.mode[Z] != MotionSetpoint::KEEP ? msg.surfacing : surfacing_;
    stream_ends_ = msg.timeout > 0.0 ? time_ + msg.timeout : NEVER;
}

void Hull::hold() {
    command_id_ = 0;
    mode_.fill(MotionSetpoint::HOLD);
}

void Hull::let_go() {
    command_id_ = 0;
    mode_.fill(MotionSetpoint::EFFORT);
}

nav_msgs::msg::Odometry Hull::odometry() const {
    nav_msgs::msg::Odometry msg;
    msg.header.frame_id = "marlin_v3/odom";
    msg.child_frame_id = "marlin_v3/base_link";
    msg.pose.pose.position.x = estimate.x;
    msg.pose.pose.position.y = estimate.y;
    msg.pose.pose.position.z = estimate.z;
    msg.pose.pose.orientation.z = std::sin(estimate.yaw / 2.0);
    msg.pose.pose.orientation.w = std::cos(estimate.yaw / 2.0);
    const Place in_body = to_frame({0.0, 0.0, pose.yaw}, {velocity.x, velocity.y});
    msg.twist.twist.linear.x = in_body.x;
    msg.twist.twist.linear.y = in_body.y;
    msg.twist.twist.linear.z = velocity.z;
    msg.twist.twist.angular.z = velocity.yaw;
    return msg;
}

sub_control_interfaces::msg::Error Hull::control_error() const {
    sub_control_interfaces::msg::Error msg;
    msg.command_id = command_id_;
    msg.mode = mode_;
    msg.xy_measured = measured();
    msg.z_measured = true;
    const auto error = [&](const Axis axis, const double off) {
        return mode_[axis] == MotionSetpoint::POSITION ? off : 0.0;
    };
    msg.pos_error = {error(X, target_.x - estimate.x), error(Y, target_.y - estimate.y),
                     error(Z, target_.z - estimate.z)};
    msg.att_error[2] = error(YAW, wrap(target_.yaw - estimate.yaw));
    return msg;
}

void Hull::step(const double time) {
    time_ = time;
    move();
    reckon();
}

void Hull::move() {
    for (std::uint8_t &mode : mode_) {
        if (mode == MotionSetpoint::VELOCITY && time_ > stream_ends_) {
            mode = MotionSetpoint::HOLD;
        }
    }
    const Place target = to_truth(target_);
    const double pace = scenario_.speed / FULL_SPEED;

    std::array<double, 2> wanted{};  // m/s, of the pool
    if (mode_[X] == MotionSetpoint::POSITION) {
        const double distance = distance_between(pose, target);
        const double speed = approach(distance, FULL_SPEED * pace * speed_[X]);
        if (distance > 0.0) {
            wanted = {speed * (target.x - pose.x) / distance, speed * (target.y - pose.y) / distance};
        }
    } else if (mode_[X] == MotionSetpoint::VELOCITY) {
        const Place in_pool = from_frame({0.0, 0.0, pose.yaw}, {wanted_velocity_[X], wanted_velocity_[Y]});
        wanted = {in_pool.x, in_pool.y};
    }
    accelerate(velocity.x, wanted[0], 0.3 * pace * DT);
    accelerate(velocity.y, wanted[1], 0.3 * pace * DT);

    const double ceiling = surfacing_ ? AFLOAT : CEILING;
    const double rise = mode_[Z] == MotionSetpoint::POSITION
                            ? approach(std::min(target.z, ceiling) - pose.z, 0.3 * pace * speed_[Z])
                        : mode_[Z] == MotionSetpoint::VELOCITY ? wanted_velocity_[Z]
                        : mode_[Z] == MotionSetpoint::EFFORT   ? 0.1  // it floats
                                                               : 0.0;
    accelerate(velocity.z, rise, 0.3 * pace * DT);
    const double turn = mode_[YAW] == MotionSetpoint::POSITION
                            ? approach(wrap(target.yaw + pushed_ - pose.yaw), pace * speed_[YAW])
                        : mode_[YAW] == MotionSetpoint::VELOCITY ? std::clamp(wanted_velocity_[YAW], -pace, pace)
                                                                 : 0.0;
    accelerate(velocity.yaw, turn, 1.0 * pace * DT);

    // A held axis stays where it came to rest.
    const auto rest = [&](const Axis axis, const double speed, const Coordinate coordinate) {
        if (mode_[axis] == MotionSetpoint::HOLD && std::fabs(speed) < 0.02) {
            target_.*coordinate = estimate.*coordinate;
            mode_[axis] = MotionSetpoint::POSITION;
        }
    };
    rest(X, std::hypot(velocity.x, velocity.y), &Place::x);
    rest(Y, std::hypot(velocity.x, velocity.y), &Place::y);
    rest(Z, velocity.z, &Place::z);
    rest(YAW, velocity.yaw, &Place::yaw);

    const Place before = pose;
    for (const Coordinate coordinate : COORDINATES) {
        pose.*coordinate += velocity.*coordinate * DT;
    }
    if (caught) {
        pose.x = before.x;
        pose.y = before.y;
        velocity.x = velocity.y = 0.0;
    }
    pose.z = std::min(pose.z, AFLOAT);
    pose.yaw = wrap(pose.yaw);
    up_against = collision();
    if (!up_against.empty()) {
        hits.try_emplace(up_against, time_);
        touched[up_against] += DT;
        pushed_ = 0.0;
        pushed_until_ = time_ + 0.3;
        if (!swing_around(before, wanted, target.yaw)) {
            give_way(before);
        }
    } else if (time_ > pushed_until_) {
        pushed_ = 0.0;
    }
}

// What the DVL and the gyro make of the way since the last time.
void Hull::reckon() {
    const Errors &errors = scenario_.errors;
    const Place way = to_frame(std::exchange(reckoned_, pose), pose);
    const double drift = (measured() ? scenario_.drift : 0.08) * std::hypot(way.x, way.y);
    const double scale = 1.0 + errors.dvl_scale;
    const Place mount = {0.0, 0.0, errors.dvl_turn};
    Place reckoned = from_frame(mount, {scale * way.x, scale * way.y});
    reckoned.z = way.z;
    reckoned.yaw = (1.0 + errors.gyro_scale) * way.yaw + errors.gyro_drift * DT;
    estimate = from_frame(estimate, reckoned);
    estimate.x += 0.6 * drift;
    estimate.y += 0.8 * drift;
}

// What stands upright gets caught in the frame of the hull: held back beside its middle the vehicle swings around it,
// by up to 1 rad in the full simulator. False if it is held in its middle, or cannot.
bool Hull::swing_around(const Place &before, const std::array<double, 2> &wanted, const double heading) {
    const double push = std::hypot(wanted[0], wanted[1]);
    if (push < 0.05) {
        return false;
    }
    const Place pole = from_frame(pose, {contact_[0], contact_[1]});
    const Place held = to_frame(before, pole);
    const Place way = to_frame({0.0, 0.0, before.yaw}, {wanted[0] / push, wanted[1] / push});
    if (way.x * held.x + way.y * held.y < 0.1) {
        return false;  // it is going away from that
    }
    const double beside = way.x * held.y - way.y * held.x;
    if (std::fabs(beside) < 0.03) {
        return false;
    }
    pushed_ = 0.9 * std::clamp(beside / 0.25, -1.0, 1.0);
    const Place free = pose;
    pose = before;
    pose.z = free.z;
    pose.yaw += std::clamp(wrap(heading + pushed_ - pose.yaw), -0.4 * DT, 0.4 * DT);
    const Place reach = from_frame({0.0, 0.0, pose.yaw}, {held.x, held.y});
    pose.x = pole.x - reach.x;
    pose.y = pole.y - reach.y;
    if (!collision().empty()) {
        pose = free;
        return false;
    }
    velocity.x = 0.1 * wanted[0] / push;
    velocity.y = 0.1 * wanted[1] / push;
    velocity.yaw = 0.0;
    return true;
}

// Up against something the vehicle only goes on the ways that are free: it may still turn, dive or move sideways.
void Hull::give_way(const Place &before) {
    constexpr Coordinate x = &Place::x, y = &Place::y, z = &Place::z, yaw = &Place::yaw;
    static const std::vector<std::vector<Coordinate>> ways = {{yaw},       {z},       {x, y},        {z, yaw},
                                                              {x, y, yaw}, {x, y, z}, {x, y, z, yaw}};
    const Place free = pose;
    for (const auto &blocked : ways) {
        pose = free;
        for (const Coordinate coordinate : blocked) {
            pose.*coordinate = before.*coordinate;
        }
        if (collision().empty()) {
            break;
        }
    }
    for (const Coordinate coordinate : COORDINATES) {
        velocity.*coordinate = pose.*coordinate == free.*coordinate ? velocity.*coordinate : 0.0;
    }
}

bool Hull::touches(const double x, const double y, const double radius) const {
    const Place at = to_frame(pose, {x, y});
    const double dx = std::max({-REAR - at.x, 0.0, at.x - FRONT});
    const double dy = std::max(std::fabs(at.y) - SIDE, 0.0);
    if (std::hypot(dx, dy) >= radius) {
        return false;
    }
    contact_ = {at.x, at.y};
    return true;
}

// Poles, the gate's legs, the board. It passes under the gate's divider and pictures.
std::string Hull::collision() const {
    const double top = pose.z + TOP, bottom = pose.z - BOTTOM;
    for (const char *row : {"slalom_1", "slalom_2", "slalom_3"}) {
        for (const double left : {-POLE_SPACING, 0.0, POLE_SPACING}) {
            const Place pole = from_frame(props_.at(row), {0.0, left});
            if (touches(pole.x, pole.y, POLE) && bottom < pole.z + POLE_HEIGHT / 2.0 &&
                top > pole.z - POLE_HEIGHT / 2.0) {
                return row;
            }
        }
    }
    const Place &gate = props_.at("gate");
    for (const double left : {-GATE_LEG, GATE_LEG}) {
        const Place leg = from_frame(gate, {0.0, left});
        if (touches(leg.x, leg.y, 0.045) && bottom < -0.2) {
            return "the gate's leg";
        }
    }
    if (touches(gate.x, gate.y, 0.025) && top > gate.z - DIVIDER) {
        return "the gate's divider";
    }
    const Place &board = props_.at("torpedo_board");
    for (int i = -3; i <= 3; ++i) {
        const Place part = from_frame(board, {0.0, BOARD * i / 3.0});
        if (touches(part.x, part.y, 0.01) && top > board.z - BOARD && bottom < board.z + BOARD) {
            return "the board";
        }
    }
    if (touches_wall()) {
        return "the wall";
    }
    const Place post = from_frame(board, {-0.3, -0.55});
    if (touches(post.x, post.y, 0.04) && bottom < PINGER) {
        return "the pinger's post";
    }
    for (const auto &[name, prop] : props_) {
        if (name.starts_with("image_") && touches(prop.x, prop.y, 0.1) && top > -0.36) {
            return "a picture of the octagon";
        }
        if (name.starts_with("bin_") && touches(prop.x, prop.y, CRATE) && bottom < prop.z) {
            return "a crate";
        }
        if (name == "table" && touches_table(prop)) {
            return "the pipes around the table";
        }
    }
    return "";
}

bool Hull::touches_wall() const {
    for (const auto &[towards, away] : scenario_.walls) {
        for (const auto &[x, y] : {std::pair{FRONT, SIDE}, {FRONT, -SIDE}, {-REAR, SIDE}, {-REAR, -SIDE}}) {
            const Place corner = to_frame(gate_, from_frame(pose, {x, y}));
            if (corner.x * std::cos(towards) + corner.y * std::sin(towards) > away) {
                contact_ = {x, y};
                return true;
            }
        }
    }
    return false;
}

bool Hull::touches_table(const Place &table) const {
    if (!touches(table.x, table.y, 0.36)) {
        return false;
    }
    // Or the open jaws land on them first.
    const auto on_them = [&](const double side) {
        const Place jaw = to_frame(table, from_frame(pose, {-0.35, -0.074 + side}));
        return std::fabs(jaw.x) > 0.31 || std::fabs(jaw.y) > 0.345;
    };
    const double lowest = jaws_open && (on_them(0.14) || on_them(-0.14)) ? JAWS_BOTTOM : FRAME_BOTTOM;
    return pose.z - lowest < table.z + PIPES;
}

// Where the DVL's beams graze the walls, and it loses the bottom.
bool Hull::among_crates() const {
    return std::ranges::any_of(props_, [this](const auto &entry) {
        return entry.first.starts_with("bin_") && pose.z < -0.8 && distance_between(entry.second, pose) < 0.6;
    });
}
