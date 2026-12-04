#!/usr/bin/env python3
"""
FinChain Intelligence Network (FIN) - Unified Launcher

Starts the web dashboard, CLI mode, or prints a system health report.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from config import initialize_fin_network, load_config, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="FinChain Intelligence Network Launcher")
    parser.add_argument(
        "--mode",
        choices=["web", "cli", "health"],
        default="web",
        help="Component to launch (default: web)",
    )
    parser.add_argument("--config", type=str, default="config/default_config.yaml")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--web-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", default=False)
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger("fin.launcher")
    cfg = load_config(args.config)

    if args.mode == "health":
        orchestrator = initialize_fin_network(cfg)
        print(json.dumps(orchestrator.health_check(), indent=2))
        return

    if args.mode == "cli":
        from app import main as cli_main

        sys.argv = ["fin-cli", "--interactive", "--config", args.config]
        cli_main()
        return

    logger.info("Launching FinChain Web Interface on http://%s:%d", args.host, args.web_port)
    from gradio_app import create_web_interface, initialize_fin_network as init_web

    no_proxy = os.environ.get("NO_PROXY", "")
    for local_host in ("127.0.0.1", "localhost"):
        if local_host not in no_proxy:
            no_proxy = f"{no_proxy},{local_host}" if no_proxy else local_host
    os.environ["NO_PROXY"] = no_proxy
    os.environ["no_proxy"] = no_proxy

    init_web(cfg)
    interface = create_web_interface()
    interface.launch(server_name=args.host, server_port=args.web_port, share=args.share)


if __name__ == "__main__":
    main()
