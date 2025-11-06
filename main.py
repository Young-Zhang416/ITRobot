import asyncio
import os
from pathlib import Path
import yaml

from bot import ITChatbot


def load_config(config_path: str = "config.yaml") -> dict:
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}
    cfg.setdefault("working_dir", "./rag_storage")
    cfg.setdefault("parser", "mineru")
    cfg.setdefault("parse_method", "auto")
    cfg.setdefault("enable_image_processing", True)
    cfg.setdefault("enable_table_processing", True)
    cfg.setdefault("enable_equation_processing", True)
    cfg.setdefault("embedding", {"model_name": "BAAI/bge-m3", "device": "cpu"})
    cfg.setdefault("llm", {"model_name": "qwen-plus"})
    cfg.setdefault("vm", {"model_name": "qwen-vl-plus"})
    cfg.setdefault("output_dir", "./output")
    return cfg


def prompt_api_config(cfg: dict) -> None:
    print("Welcome to RAGAnything IT Robot!")
    api_key = input("Please enter your OpenAI API key (press Enter to keep current): ").strip()
    base_url = input("Please enter your OpenAI API base URL (or press Enter to use default): ").strip()
    if api_key:
        cfg["api_key"] = api_key
    if base_url:
        cfg["base_url"] = base_url


def print_menu() -> None:
    print("\n=== IT Robot Menu ===")
    print("1) Process a single document")
    print("2) Process a folder of documents (batch)")
    print("3) Start chatting")
    print("4) Settings")
    print("5) Exit")


def ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


async def process_single(bot: ITChatbot, cfg: dict):
    default_doc = "./docs/unilip.pdf"
    file_path = input(f"Enter file path (default: {default_doc}): ").strip() or default_doc
    if not os.path.isfile(file_path):
        print(f"[Warn] File not found: {file_path}")
        return
    out_dir = cfg.get("output_dir", "./output")
    ensure_dir(out_dir)
    parse_method = cfg.get("parse_method", "auto")
    await bot.process_document(file_path=file_path, output_dir=out_dir, parse_method=parse_method)
    print("[OK] Document processed.")


async def process_folder(bot: ITChatbot, cfg: dict):
    default_folder = "./docs"
    folder = input(f"Enter folder path (default: {default_folder}): ").strip() or default_folder
    if not os.path.isdir(folder):
        print(f"[Warn] Folder not found: {folder}")
        return
    out_dir = cfg.get("output_dir", "./output")
    ensure_dir(out_dir)
    parse_method = cfg.get("parse_method", "auto")
    await bot.process_documents(file_paths=folder, output_dir=out_dir, parse_method=parse_method)
    print("[OK] Folder processed (batch).")


async def chat_loop(bot: ITChatbot):
    print("\n--- Chat started (type 'exit' to leave) ---")
    while True:
        q = input("You: ").strip()
        if q.lower() in ("exit", "quit"):
            print("Bye.")
            break
        try:
            ans = await bot.aquery(query_text=q, mode="hybrid")
            print(f"Bot: {ans}")
        except ValueError as ve:
            msg = str(ve)
            print(f"[Error] {msg}")
            print("Tip: Please process at least one document before chatting (menu 1 or 2).")
        except Exception as e:
            print(f"[Error] {e}")


async def settings(cfg: dict):
    print("\n--- Settings ---")
    print(f"Current working_dir: {cfg.get('working_dir')}")
    print(f"Current parser: {cfg.get('parser')}")
    print(f"Current parse_method: {cfg.get('parse_method')}")
    print(f"Image/Table/Equation: {cfg.get('enable_image_processing')}/{cfg.get('enable_table_processing')}/{cfg.get('enable_equation_processing')}")
    print(f"Embedding: {cfg.get('embedding')}")
    print(f"LLM: {cfg.get('llm')}")
    print(f"VLM: {cfg.get('vm')}")
    print(f"Output dir: {cfg.get('output_dir')}")
    print("Note: API key and base_url can be set at startup prompt.")

    new_output = input("Set output dir (press Enter to keep): ").strip()
    if new_output:
        cfg["output_dir"] = new_output
        ensure_dir(new_output)
        print("[OK] Output dir updated.")


async def main():
    cfg = load_config("config.yaml")
    prompt_api_config(cfg)

    bot = ITChatbot(cfg)

    ensure_dir(cfg.get("output_dir", "./output"))

    while True:
        print_menu()
        choice = input("Select: ").strip()
        if choice == "1":
            await process_single(bot, cfg)
        elif choice == "2":
            await process_folder(bot, cfg)
        elif choice == "3":
            await chat_loop(bot)
        elif choice == "4":
            await settings(cfg)
        elif choice == "5":
            print("Exiting RAGAnything IT Robot. Goodbye!")
            break
        else:
            print("Please select 1-5.")

    bot.close()


if __name__ == "__main__":
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())