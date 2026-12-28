#pragma once

#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace sub_mission {

// An answer counts even after the tree node that asked was halted.
class Payload {
   public:
    // Empty until the driver has answered.
    using Answer = std::function<std::optional<bool>()>;

    bool is_spent(const std::string& item) const { return spent_.contains(item); }
    const std::set<std::string>& spent() const { return spent_; }
    // 2 when both are gone.
    int next(const std::string& kind) const;

    void expect(const std::string& item, Answer gone);
    bool collect_answers();

    void reset(std::set<std::string> spent = {});

   private:
    struct Asked {
        std::string item;
        Answer gone;
    };

    std::set<std::string> spent_;
    std::vector<Asked> asked_;
};

}
