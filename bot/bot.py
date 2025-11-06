import asyncio
import os
from raganything import RAGAnything, RAGAnythingConfig
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc
from sentence_transformers import SentenceTransformer
import logging


class ITChatbot:
    def __init__(self, config):
        self.config = config

        self.api_key = config.get("api_key", os.getenv("DASHSCOPE_API_KEY"))
        if not self.api_key:
            raise ValueError("API key for DashScope is required.")
        self.base_url = config.get("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        self.logger = logging.getLogger("ITChatbot")

        self.logger.info("🤖 Initializing ITChatbot...")

        self.rag_config = RAGAnythingConfig(
            working_dir=config.get("working_dir", "./rag_storage"),
            parser=config.get("parser", "mineru"),
            parse_method=config.get("parse_method", "auto"),
            enable_equation_processing=config.get("enable_equation_processing", False),
            enable_image_processing=config.get("enable_image_processing", False),
            enable_table_processing=config.get("enable_table_processing", False),
        )

        self.rag = RAGAnything(
            config=self.rag_config,
            llm_model_func=self.llm_model_func,
            vision_model_func=self.vision_model_func,
            embedding_func=self.embedding_func(),
        )

    # LLM
    def llm_model_func(self, prompt, system_prompt=None, history_messages=[], **kwargs):
        self.logger.info(f"⏳ Invoking LLM model: {self.config['llm'].get('model_name', 'qwen-plus')}")
        return openai_complete_if_cache(
            model=self.config["llm"].get("model_name", "qwen-plus"),
            prompt=prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            api_key=self.api_key,
            base_url=self.base_url,
            **kwargs,
        )

    # Vision
    def vision_model_func(
        self,
        prompt,
        system_prompt=None,
        history_messages=[],
        image_data=None,
        messages=None,
        **kwargs,
    ):
        vm_model = self.config.get("vm", {}).get("model_name", "qwen-vl-plus")
        self.logger.info(f"⏳ Invoking vision model: {vm_model}")
        if messages:
            return openai_complete_if_cache(
                model=vm_model,
                prompt="",
                system_prompt=None,
                history_messages=[],
                messages=messages,
                api_key=self.api_key,
                base_url=self.base_url,
                **kwargs,
            )
        elif image_data:
            return openai_complete_if_cache(
                model=vm_model,
                prompt="",
                system_prompt=None,
                history_messages=[],
                messages=[
                    (
                        {"role": "system", "content": system_prompt}
                        if system_prompt
                        else None
                    ),
                    (
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": f"data:image/jpeg;base64,{image_data}"
                                    },
                                },
                            ],
                        }
                        if image_data
                        else {"role": "user", "content": prompt}
                    ),
                ],
                api_key=self.api_key,
                base_url=self.base_url,
                **kwargs,
            )
        else:
            return self.llm_model_func(
                prompt, system_prompt, history_messages, **kwargs
            )

    # embedding
    def embedding_func(self):
        embedding_model_name = self.config["embedding"].get(
            "model_name", "sentence-transformers/all-mpnet-base-v2"
        )
        self.logger.info(f"⏳ Loading embedding model: {embedding_model_name}")
        embedding_model = SentenceTransformer(
            embedding_model_name, device=self.config["embedding"].get("device", "cpu")
        )

        async def aencode(texts):
            result = await asyncio.to_thread(
                embedding_model.encode,
                texts,
                convert_to_tensor=False,
                show_progress_bar=False,
            )
            return result.tolist()

        return EmbeddingFunc(
            embedding_dim=embedding_model.get_sentence_embedding_dimension(),
            max_token_size=embedding_model.get_max_seq_length(),
            func=aencode,
        )

    async def process_document(
        self, file_path, output_dir="./output", parse_method="auto"
    ):
        self.logger.info(f"📄 Processing document: {file_path}, output to {output_dir}, parse_method is {parse_method}")
        await self.rag.process_document_complete(
            file_path=file_path, output_dir=output_dir, parse_method=parse_method
        )
        
    async def process_documents(
        self, file_paths, output_dir="./output", parse_method="auto"
    ):
        self.logger.info(f"📄 Processing documents: {file_paths}, output to {output_dir}, parse_method is {parse_method}")
        await self.rag.process_folder_complete(
            folder_path=file_paths, output_dir=output_dir, parse_method=parse_method
        )

    async def aquery(self, query_text, mode="hybrid"):
        self.logger.info(f"💬 Querying: {query_text} with mode: {mode}")
        return await self.rag.aquery(query_text, mode=mode)

    async def aquery_multimodal(self, query_text, multimodal_content, mode="hybrid"):
        self.logger.info(f"💬 Multimodal Querying: {query_text} with mode: {mode}")
        return await self.rag.aquery_with_multimodal(
            query_text, multimodal_content=multimodal_content, mode=mode
        )

    def close(self):
        self.logger.info("🔒 Closing ITChatbot resources...")
        self.rag.close()