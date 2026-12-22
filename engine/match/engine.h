// A UCI engine running as a child process.
#pragma once

#include <sys/types.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace match {

struct EngineSpec {
    std::string name;
    std::vector<std::string> command;  // program and arguments
    std::vector<std::string> env;      // KEY=VALUE, added to ours
    std::vector<std::pair<std::string, std::string>> options;
    uint64_t nodes = 0;  // limit per move: nodes, or else movetime
    int movetime_ms = 0;
};

// STOPPED: the whole match is being stopped, the engine is not at fault.
enum class Status { OK, CRASHED, TIMEOUT, STOPPED };

struct Reply {
    Status status = Status::OK;
    std::string bestmove;
    std::optional<int> score;  // for the side to move; mate in n moves is +-(32000 - n)
    int depth = 0;
    uint64_t nodes = 0;
    double ms = 0;
};

class Engine {
   public:
    // Every wait ends early once `stop_fd` becomes readable.
    Engine(const EngineSpec& spec, int stop_fd) : spec_(spec), stop_fd_(stop_fd) {}
    Engine(const Engine&) = delete;
    ~Engine() { kill(); }

    bool running() const { return pid_ > 0; }
    // Spawns the process, performs the UCI handshake and sets the options.
    Status start(int timeout_ms);
    Status new_game(int timeout_ms);
    // Sends `position` (a complete command line) and `go`, then waits for bestmove.
    Reply go(const std::string& position, const std::string& limit, int timeout_ms);
    // Kills the engine's process group.
    void kill();

   private:
    bool send(const std::string& text);
    Status read_line(std::string& line, int64_t deadline_us);
    Status wait_for(const char* answer, int timeout_ms);

    const EngineSpec& spec_;
    int stop_fd_;
    pid_t pid_ = -1;
    int in_ = -1, out_ = -1;  // the engine's stdin and stdout
    std::string buffer_;
    size_t consumed_ = 0;
};

}  // namespace match
