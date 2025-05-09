# clinical_rag/main.py
import os
import sys
import logging
import argparse
from pathlib import Path
import subprocess
import threading
import time

# Add src directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clinical_rag.src.config import config

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def start_api_server(host: str = None, port: int = None):
    """Start the FastAPI server"""
    from clinical_rag.src.api.server import app
    import uvicorn

    host = host or config.host
    port = port or config.port

    logger.info(f"Starting API server at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


def start_ui(port: int = 8501):
    """Start the Streamlit UI"""
    ui_path = Path(__file__).parent / "src" / "ui" / "streamlit_app.py"

    logger.info(f"Starting Streamlit UI at http://localhost:{port}")
    subprocess.run([
        "streamlit", "run", str(ui_path),
        "--server.port", str(port),
        "--browser.serverAddress", "localhost",
        "--browser.gatherUsageStats", "false",
    ])


def start_services(api_only: bool = False, ui_only: bool = False, api_port: int = None, ui_port: int = None):
    """Start the API server and UI"""
    if api_only and ui_only:
        logger.error("Cannot specify both --api-only and --ui-only")
        sys.exit(1)

    api_host = config.host
    api_port = api_port or config.port
    ui_port = ui_port or 8501

    if not ui_only:
        # Start API server
        if api_only:
            start_api_server(api_host, api_port)
        else:
            api_thread = threading.Thread(target=start_api_server, args=(api_host, api_port), daemon=True)
            api_thread.start()
            logger.info(f"API server started in background at http://{api_host}:{api_port}")

            # Wait for API to start
            time.sleep(2)

    if not api_only:
        # Set environment variable for UI
        os.environ["CLINICAL_RAG_API_URL"] = f"http://{api_host}:{api_port}"

        # Start UI
        start_ui(ui_port)


def check_ollama():
    """Check if Ollama is running and the model is available"""
    from clinical_rag.src.llm_integration.ollama_client import OllamaClient

    logger.info("Checking Ollama...")

    try:
        client = OllamaClient()
        if client._verify_connection():
            logger.info("Ollama is running and the model is available")
            return True
        else:
            logger.warning("Ollama is not running or the model is not available")
            return False
    except Exception as e:
        logger.error(f"Error checking Ollama: {e}")
        return False


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Clinical Guidelines RAG System")
    parser.add_argument("--api-only", action="store_true", help="Start only the API server")
    parser.add_argument("--ui-only", action="store_true", help="Start only the UI")
    parser.add_argument("--api-port", type=int, default=None, help="API server port (default: 8000)")
    parser.add_argument("--ui-port", type=int, default=None, help="UI port (default: 8501)")
    parser.add_argument("--skip-checks", action="store_true", help="Skip initialization checks")

    args = parser.parse_args()

    # Welcome message
    print("\n" + "=" * 80)
    print("Clinical Guidelines RAG System")
    print("=" * 80 + "\n")

    # Create necessary directories
    config.create_directories()

    # Check Ollama
    if not args.skip_checks:
        ollama_running = check_ollama()
        if not ollama_running:
            print("\nTo start Ollama, run the following commands in a separate terminal:")
            print("  ollama serve")
            print("  ollama pull deepseek-r1")
            print("\nThen start this application again or use --skip-checks to skip this check.\n")

            # Ask for confirmation to continue
            if input("Continue anyway? (y/n): ").lower() != "y":
                sys.exit(1)

    # Start services
    try:
        start_services(
            api_only=args.api_only,
            ui_only=args.ui_only,
            api_port=args.api_port,
            ui_port=args.ui_port
        )
    except KeyboardInterrupt:
        logger.info("Shutting down...")
    except Exception as e:
        logger.error(f"Error starting services: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
