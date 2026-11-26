"""Command line entry points for scene preparation and rendering."""

import argparse
import sys
from importlib import import_module

COMMANDS = {
    "decode": ("gsrender.decode", "main", "decode an LCC2 cloud to PLY"),
    "merge": ("gsrender.mesh", "main", "merge triangle mesh chunks"),
    "terrain": ("gsrender.scene", "terrain_main", "export simulation terrain around a trajectory"),
    "render": ("gsrender.cli.render_trajectory", "main", "render a trajectory"),
    "bench": ("gsrender.cli.bench_sim", "main", "benchmark simulation camera packs"),
}


def main() -> int:
    parser = argparse.ArgumentParser(prog="gsrender")
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name, (_, _, description) in COMMANDS.items():
        subcommands.add_parser(name, help=description, add_help=False)
    args = parser.parse_args(sys.argv[1:2])
    module, function, _ = COMMANDS[args.command]
    return getattr(import_module(module), function)(sys.argv[2:])
