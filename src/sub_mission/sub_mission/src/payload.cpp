#include "sub_mission/payload.hpp"

#include <utility>

namespace sub_mission {

int Payload::next(const std::string& kind) const {
    return static_cast<int>(spent_.count(kind + "_0") + spent_.count(kind + "_1"));
}

void Payload::expect(const std::string& item, Answer gone) { asked_.push_back({item, std::move(gone)}); }

bool Payload::collect_answers() {
    const std::size_t before = spent_.size();
    std::erase_if(asked_, [this](const Asked& asked) {
        const std::optional<bool> gone = asked.gone();
        if (gone.value_or(false)) {
            spent_.insert(asked.item);
        }
        return gone.has_value();
    });
    return spent_.size() > before;
}

void Payload::reset(std::set<std::string> spent) {
    spent_ = std::move(spent);
    asked_.clear();
}

}
