# src/inference/run_inference.py

import argparse
import yaml
from src.inference.inference_engine import InferenceEngine
from src.utils.logger import setup_logging

def main(config_path, input_text=None):
    setup_logging()
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # If no text from CLI, prompt user for input
    if input_text is None or input_text.strip() == "":
        default = config["inference"].get("text_input", "Hello, this is a test.")
        try:
            input_text = input(f"Enter text to synthesize (press Enter for default):\n  Default: {default[:60]}{'...' if len(default) > 60 else ''}\n> ").strip()
        except EOFError:
            input_text = ""
        if not input_text:
            input_text = default

    engine = InferenceEngine(config)
    engine.synthesize(input_text)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run TTS inference. Pass --text or type when prompted.")
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--text", required=False, help="Text to synthesize (optional; if omitted, you will be prompted)")
    args = parser.parse_args()
    main(args.config, args.text)
