#include "engine.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <sstream>

extern char** environ;

namespace match {

namespace {

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Reads depth, nodes and score from an `info` line into `reply`.
void parse_info(const std::string& line, Reply& reply) {
    std::istringstream in(line);
    std::string word;
    while (in >> word && word != "pv" && word != "string") {
        if (word == "depth") in >> reply.depth;
        else if (word == "nodes") in >> reply.nodes;
        else if (word == "score") {
            std::string kind, bound;
            int value = 0;
            if (!(in >> kind >> value)) return;
            if (kind == "mate") value = value > 0 ? 32000 - value : -32000 - value;
            reply.score = value;
        }
    }
}

}  // namespace

Status Engine::start(int timeout_ms) {
    kill();
    int to_child[2], from_child[2];
    // Close-on-exec keeps other workers' engines from holding our pipes open.
    if (pipe2(to_child, O_CLOEXEC)) return Status::CRASHED;
    if (pipe2(from_child, O_CLOEXEC)) {
        close(to_child[0]);
        close(to_child[1]);
        return Status::CRASHED;
    }

    std::vector<std::string> env = spec_.env;
    for (char** entry = environ; *entry; ++entry) {
        const std::string text = *entry;
        const std::string key = text.substr(0, text.find('=') + 1);
        bool overridden = false;
        for (const std::string& own : spec_.env) overridden |= own.starts_with(key);
        if (!overridden) env.push_back(text);
    }
    std::vector<char*> argv, envp;
    for (const std::string& arg : spec_.command) argv.push_back(const_cast<char*>(arg.c_str()));
    for (const std::string& entry : env) envp.push_back(const_cast<char*>(entry.c_str()));
    argv.push_back(nullptr);
    envp.push_back(nullptr);

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, to_child[0], 0);
    posix_spawn_file_actions_adddup2(&actions, from_child[1], 1);
    // Its own process group: Ctrl-C reaches only us, and kill() takes the engine's children too.
    posix_spawnattr_t attributes;
    posix_spawnattr_init(&attributes);
    sigset_t defaults;
    sigemptyset(&defaults);
    sigaddset(&defaults, SIGPIPE);
    posix_spawnattr_setsigdefault(&attributes, &defaults);
    posix_spawnattr_setflags(&attributes, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGDEF);

    pid_t pid = -1;
    const int error = posix_spawnp(&pid, argv[0], &actions, &attributes, argv.data(), envp.data());
    posix_spawnattr_destroy(&attributes);
    posix_spawn_file_actions_destroy(&actions);
    close(to_child[0]);
    close(from_child[1]);
    in_ = to_child[1];
    out_ = from_child[0];
    if (error) {
        kill();
        return Status::CRASHED;
    }
    pid_ = pid;

    if (!send("uci\n")) return Status::CRASHED;
    Status status = wait_for("uciok", timeout_ms);
    if (status != Status::OK) return status;
    std::string setup;
    for (const auto& [name, value] : spec_.options) setup += "setoption name " + name + " value " + value + "\n";
    if (!send(setup + "isready\n")) return Status::CRASHED;
    return wait_for("readyok", timeout_ms);
}

Status Engine::new_game(int timeout_ms) {
    if (!send("ucinewgame\nisready\n")) return Status::CRASHED;
    return wait_for("readyok", timeout_ms);
}

Reply Engine::go(const std::string& position, const std::string& limit, int timeout_ms) {
    Reply reply;
    const int64_t start = now_us();
    if (!send(position + "go " + limit + "\n")) {
        reply.status = Status::CRASHED;
        return reply;
    }
    std::string line, scored, counted;
    while (true) {
        reply.status = read_line(line, start + int64_t(timeout_ms) * 1000);
        if (reply.status != Status::OK) return reply;
        if (line.starts_with("bestmove")) break;
        if (!line.starts_with("info ") || line.starts_with("info string")) continue;
        // Only the last lines matter, so parse them once, after the search.
        const size_t multipv = line.find(" multipv ");
        if (multipv != std::string::npos && line.compare(multipv, 11, " multipv 1 ") != 0) continue;
        if (line.find(" score ") != std::string::npos && line.find("bound") == std::string::npos) scored = line;
        else if (line.find(" nodes ") != std::string::npos) counted = line;
    }
    reply.ms = double(now_us() - start) / 1000;
    parse_info(scored, reply);
    parse_info(counted, reply);
    std::istringstream in(line);
    in >> line >> reply.bestmove;
    return reply;
}

void Engine::kill() {
    if (in_ >= 0) close(in_);
    if (out_ >= 0) close(out_);
    in_ = out_ = -1;
    if (pid_ > 0) {
        ::kill(-pid_, SIGKILL);
        while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {
        }
        pid_ = -1;
    }
    buffer_.clear();
    consumed_ = 0;
}

// SIGPIPE must be ignored by the caller, so that a dead engine shows up as an error here.
bool Engine::send(const std::string& text) {
    size_t done = 0;
    while (done < text.size()) {
        const ssize_t n = write(in_, text.data() + done, text.size() - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += size_t(n);
    }
    return true;
}

Status Engine::read_line(std::string& line, int64_t deadline_us) {
    while (true) {
        const size_t end = buffer_.find('\n', consumed_);
        if (end != std::string::npos) {
            line.assign(buffer_, consumed_, end - consumed_);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            consumed_ = end + 1;
            return Status::OK;
        }
        buffer_.erase(0, consumed_);
        consumed_ = 0;
        const int64_t left = deadline_us - now_us();
        if (left <= 0 || buffer_.size() > (1 << 20)) return Status::TIMEOUT;
        pollfd fds[2] = {{out_, POLLIN, 0}, {stop_fd_, POLLIN, 0}};
        const int ready = poll(fds, 2, int((left + 999) / 1000));
        if (ready < 0 && errno != EINTR) return Status::CRASHED;
        if (ready <= 0) continue;
        if (fds[1].revents) return Status::STOPPED;
        char chunk[4096];
        const ssize_t n = read(out_, chunk, sizeof chunk);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return Status::CRASHED;
        buffer_.append(chunk, size_t(n));
    }
}

Status Engine::wait_for(const char* answer, int timeout_ms) {
    const int64_t deadline = now_us() + int64_t(timeout_ms) * 1000;
    std::string line;
    Status status;
    while ((status = read_line(line, deadline)) == Status::OK && line != answer) {
    }
    return status;
}

}  // namespace match
