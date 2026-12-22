#!/bin/sh
# A UCI engine that misbehaves on request: good | crash | hang | illegal. "good" only knows one white move.
while read -r line; do
    case $line in
        uci) echo uciok ;;
        isready) echo readyok ;;
        go*)
            case $1 in
                good) echo "info depth 1 nodes 1 score cp ${FAKE_SCORE:-0} pv e2e4"; echo "bestmove e2e4" ;;
                crash) exit 1 ;;
                hang) exec sleep 30 ;;
                illegal) echo "bestmove a1a1" ;;
            esac ;;
        quit) exit 0 ;;
    esac
done
