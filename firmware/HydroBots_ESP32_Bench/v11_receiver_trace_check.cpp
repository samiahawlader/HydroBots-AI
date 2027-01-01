// Host-compiled parity check using the exact ESP32 bench receiver core.
#include "receiver_core.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ifstream input(argv[1]);
    if (!input) return 2;
    hydrobots::Receiver receiver;
    std::string line;
    std::size_t checks = 0;
    while (std::getline(input, line)) {
        if (line == "new") {
            receiver = hydrobots::Receiver{};
            continue;
        }
        std::istringstream row(line);
        std::string action, hex, status;
        unsigned int now;
        int armed, emergency, left, right, net;
        if (!(row >> action >> now >> armed >> emergency >> hex >> left >> right >> net >> status)) return 3;
        hydrobots::Output actual;
        if (action == "tick") {
            actual = receiver.tick(now, armed, emergency);
        } else if (action == "receive") {
            std::string wire;
            if (hex.size() % 2) return 3;
            for (std::size_t offset = 0; offset < hex.size(); offset += 2) {
                wire.push_back(static_cast<char>(std::stoul(hex.substr(offset, 2), nullptr, 16)));
            }
            actual = receiver.receive(wire.data(), wire.size(), now, armed, emergency);
        } else return 3;
        if (actual.left != left || actual.right != right || actual.netWindow != bool(net) || actual.status != status) {
            std::cerr << "Receiver mismatch after " << checks << " events at " << now << " ms: expected "
                      << status << ", actual " << actual.status << '\n';
            return 1;
        }
        ++checks;
    }
    if (!checks) return 3;
    std::cout << "CPP_RECEIVER_PARITY " << checks << " events passed\n";
}
