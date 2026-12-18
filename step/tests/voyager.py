"""Minimal stub of the Voyager-provided module so the step imports and its CLI
dispatch can be tested off-host. The real PipelineStep lives in the HQ Python.

main() mimics just enough of HQ's contract: HQ invokes `<python> step.py info`
and expects the info() dict as JSON on stdout. This lets a test confirm `info`
is NOT swallowed by the --check self-check.
"""
import sys
import json


class PipelineStep:
    def __init__(self):
        pass

    @staticmethod
    def main(step):
        if "info" in sys.argv[1:]:
            print(json.dumps(step.info()))
        elif "run" in sys.argv[1:]:
            print("run")
