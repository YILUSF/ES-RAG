import asyncio
import os
from tqdm.asyncio import tqdm as tqdm_async
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import partial
from typing import Type, cast

from .llm import (
    gpt_4o_mini_complete,
    openai_embedding,
)
from .operate import (
    chunking_by_token_size,
    extract_entities,
    # local_query,global_query,hybrid_query,
    kg_query,
    generate_with_vision,
)

from .utils import (
    EmbeddingFunc,
    compute_mdhash_id,
    limit_async_func_call,
    convert_response_to_json,
    logger,
    set_logger,
)
from .base import (
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
    StorageNameSpace,
    QueryParam,
)

from .storage import (
    JsonKVStorage,
    NanoVectorDBStorage,
    NetworkXStorage,
)

# future KG integrations

# from .kg.ArangoDB_impl import (
#     GraphStorage as ArangoDBStorage
# )

# ---------------------------实验用：声明向量的维度是512------------------------------------------
class DummyEmbedding:
    def __init__(self, embedding_dim: int):
        self.embedding_dim = embedding_dim

    async def __call__(self, texts):
        raise RuntimeError("DummyEmbedding should not be called")
# ---------------------------实验用：声明向量的维度是512------------------------------------------



def lazy_external_import(module_name: str, class_name: str):
    """Lazily import a class from an external module based on the package of the caller."""

    # Get the caller's module and package
    import inspect

    caller_frame = inspect.currentframe().f_back
    module = inspect.getmodule(caller_frame)
    package = module.__package__ if module else None

    def import_class(*args, **kwargs):
        import importlib

        # Import the module using importlib
        module = importlib.import_module(module_name, package=package)

        # Get the class from the module and instantiate it
        cls = getattr(module, class_name)
        return cls(*args, **kwargs)

    return import_class


Neo4JStorage = lazy_external_import(".kg.neo4j_impl", "Neo4JStorage")
OracleKVStorage = lazy_external_import(".kg.oracle_impl", "OracleKVStorage")
OracleGraphStorage = lazy_external_import(".kg.oracle_impl", "OracleGraphStorage")
OracleVectorDBStorage = lazy_external_import(".kg.oracle_impl", "OracleVectorDBStorage")
MilvusVectorDBStorge = lazy_external_import(".kg.milvus_impl", "MilvusVectorDBStorge")
MongoKVStorage = lazy_external_import(".kg.mongo_impl", "MongoKVStorage")
ChromaVectorDBStorage = lazy_external_import(".kg.chroma_impl", "ChromaVectorDBStorage")
TiDBKVStorage = lazy_external_import(".kg.tidb_impl", "TiDBKVStorage")
TiDBVectorDBStorage = lazy_external_import(".kg.tidb_impl", "TiDBVectorDBStorage")


def always_get_an_event_loop() -> asyncio.AbstractEventLoop:
    """
    Ensure that there is always an event loop available.

    This function tries to get the current event loop. If the current event loop is closed or does not exist,
    it creates a new event loop and sets it as the current event loop.

    Returns:
        asyncio.AbstractEventLoop: The current or newly created event loop.
    """
    try:
        # Try to get the current event loop
        current_loop = asyncio.get_event_loop()
        if current_loop.is_closed():
            raise RuntimeError("Event loop is closed.")
        return current_loop

    except RuntimeError:
        # If no event loop exists or it is closed, create a new one
        logger.info("Creating a new event loop in main thread.")
        new_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(new_loop)
        return new_loop


@dataclass
class HyperGraphRAG:
    working_dir: str = field(
        default_factory=lambda: f"hypergraphrag_cache_{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}"
    )
    # Default not to use embedding cache
    embedding_cache_config: dict = field(
        default_factory=lambda: {
            "enabled": False,
            "similarity_threshold": 0.95,
            "use_llm_check": False,
        }
    )
    kv_storage: str = field(default="JsonKVStorage")
    vector_storage: str = field(default="NanoVectorDBStorage")
    graph_storage: str = field(default="NetworkXStorage")

    current_log_level = logger.level
    log_level: str = field(default=current_log_level)

    # text chunking
    chunk_token_size: int = 1200
    chunk_overlap_token_size: int = 100
    tiktoken_model_name: str = "gpt-4o-mini"

    # entity extraction
    entity_extract_max_gleaning: int = 2
    entity_summary_to_max_tokens: int = 500

    # node embedding
    node_embedding_algorithm: str = "node2vec"
    node2vec_params: dict = field(
        default_factory=lambda: {
            "dimensions": 1536,
            "num_walks": 10,
            "walk_length": 40,
            "window_size": 2,
            "iterations": 3,
            "random_seed": 3,
        }
    )

    # embedding_func: EmbeddingFunc = field(default_factory=lambda:hf_embedding)
    embedding_func: EmbeddingFunc = field(default_factory=lambda: openai_embedding)
    embedding_batch_num: int = 32
    embedding_func_max_async: int = 16

    # LLM
    llm_model_func: callable = gpt_4o_mini_complete  # hf_model_complete#
    llm_model_name: str = "meta-llama/Llama-3.2-1B-Instruct"  #'meta-llama/Llama-3.2-1B'#'google/gemma-2-2b-it'
    llm_model_max_token_size: int = 32768
    llm_model_max_async: int = 16
    llm_model_kwargs: dict = field(default_factory=dict)

    # storage
    vector_db_storage_cls_kwargs: dict = field(default_factory=dict)

    enable_llm_cache: bool = True

    # extension
    addon_params: dict = field(default_factory=dict)
    convert_response_to_json_func: callable = convert_response_to_json

    def __post_init__(self):
        # ========================================== 添加 CLIP Encoder ==================================
        try:
            from clip_image_encoder import CLIPEncoder   # 
            self.clip_image_encoder = CLIPEncoder()
        except Exception as e:
            logger.error(f"Failed to initialize CLIPImageEncoder: {e}")
            self.clip_image_encoder = None
        # =====================================================================================================

        log_file = os.path.join("hypergraphrag.log")
        set_logger(log_file)
        logger.setLevel(self.log_level)

        logger.info(f"Logger initialized for working directory: {self.working_dir}")

        _print_config = ",\n  ".join([f"{k} = {v}" for k, v in asdict(self).items()])
        logger.debug(f"HyperGraphRAG init with param:\n  {_print_config}\n")


        self.key_string_value_json_storage_cls: Type[BaseKVStorage] = (
            self._get_storage_class()[self.kv_storage]
        )
        self.vector_db_storage_cls: Type[BaseVectorStorage] = self._get_storage_class()[
            self.vector_storage
        ]
        self.graph_storage_cls: Type[BaseGraphStorage] = self._get_storage_class()[
            self.graph_storage
        ]

        if not os.path.exists(self.working_dir):
            logger.info(f"Creating working directory {self.working_dir}")
            os.makedirs(self.working_dir)

        self.llm_response_cache = (
            self.key_string_value_json_storage_cls(
                namespace="llm_response_cache",
                global_config=asdict(self),
                embedding_func=None,
            )
            if self.enable_llm_cache
            else None
        )
        self.embedding_func = limit_async_func_call(self.embedding_func_max_async)(
            self.embedding_func
        )

        self.full_docs = self.key_string_value_json_storage_cls(
            namespace="full_docs",
            global_config=asdict(self),
            embedding_func=self.embedding_func,
        )
        self.text_chunks = self.key_string_value_json_storage_cls(
            namespace="text_chunks",
            global_config=asdict(self),
            embedding_func=self.embedding_func,
        )
        self.chunk_entity_relation_graph = self.graph_storage_cls(
            namespace="chunk_entity_relation",
            global_config=asdict(self),
            embedding_func=self.embedding_func,
        )

        self.entities_vdb = self.vector_db_storage_cls(
            namespace="entities",
            global_config=asdict(self),
            embedding_func=self.embedding_func,
            meta_fields={"entity_name"},
        )

        # ========================================== 图片向量进行单独存储 ==================================================
        self.image_entities_vdb = self.vector_db_storage_cls(
            namespace="image_entities",
            global_config=asdict(self),
            embedding_func=DummyEmbedding(512),   # ❗ 图像向量是外部给的
            meta_fields={"entity_name"},
        )
        # ================================================================================================================



        # ========================================== ✅ 把不可序列化的对象放到 addon_params，供 kg_query 使用 =======================================
        self.addon_params["clip_encoder"] = self.clip_image_encoder
        self.addon_params["image_entities_vdb"] = self.image_entities_vdb

        # ================================================================================================================


        self.hyperedges_vdb = self.vector_db_storage_cls(
            namespace="hyperedges",
            global_config=asdict(self),
            embedding_func=self.embedding_func,
            meta_fields={"hyperedge_name"},
        )
        self.chunks_vdb = self.vector_db_storage_cls(
            namespace="chunks",
            global_config=asdict(self),
            embedding_func=self.embedding_func,
        )

        self.llm_model_func = limit_async_func_call(self.llm_model_max_async)(
            partial(
                self.llm_model_func,
                hashing_kv=self.llm_response_cache,
                **self.llm_model_kwargs,
            )
        )
        logger.info(f"clip_encoder in addon_params: {self.addon_params.get('clip_encoder') is not None}")
        logger.info(f"image_entities_vdb in addon_params: {self.addon_params.get('image_entities_vdb') is not None}")


    def _get_storage_class(self) -> Type[BaseGraphStorage]:
        return {
            # kv storage
            "JsonKVStorage": JsonKVStorage,
            "OracleKVStorage": OracleKVStorage,
            "MongoKVStorage": MongoKVStorage,
            "TiDBKVStorage": TiDBKVStorage,
            # vector storage
            "NanoVectorDBStorage": NanoVectorDBStorage,
            "OracleVectorDBStorage": OracleVectorDBStorage,
            "MilvusVectorDBStorge": MilvusVectorDBStorge,
            "ChromaVectorDBStorage": ChromaVectorDBStorage,
            "TiDBVectorDBStorage": TiDBVectorDBStorage,
            # graph storage
            "NetworkXStorage": NetworkXStorage,
            "Neo4JStorage": Neo4JStorage,
            "OracleGraphStorage": OracleGraphStorage,
            # "ArangoDBStorage": ArangoDBStorage
        }

    def insert(self, string_or_strings):
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.ainsert(string_or_strings))

    async def ainsert(self, string_or_strings):
        update_storage = False
        try:
            if isinstance(string_or_strings, str):
                string_or_strings = [string_or_strings]

            new_docs = {
                compute_mdhash_id(c.strip(), prefix="doc-"): {"content": c.strip()}
                for c in string_or_strings
            }
            _add_doc_keys = await self.full_docs.filter_keys(list(new_docs.keys()))
            new_docs = {k: v for k, v in new_docs.items() if k in _add_doc_keys}
            if not len(new_docs):
                logger.warning("All docs are already in the storage")
                return
            update_storage = True
            logger.info(f"[New Docs] inserting {len(new_docs)} docs")

            inserting_chunks = {}
            for doc_key, doc in tqdm_async(
                new_docs.items(), desc="Chunking documents", unit="doc"
            ):
                chunks = {
                    compute_mdhash_id(dp["content"], prefix="chunk-"): {
                        **dp,
                        "full_doc_id": doc_key,
                    }
                    for dp in chunking_by_token_size(
                        doc["content"],
                        overlap_token_size=self.chunk_overlap_token_size,
                        max_token_size=self.chunk_token_size,
                        tiktoken_model=self.tiktoken_model_name,
                    )
                }
                inserting_chunks.update(chunks)
            _add_chunk_keys = await self.text_chunks.filter_keys(
                list(inserting_chunks.keys())
            )
            inserting_chunks = {
                k: v for k, v in inserting_chunks.items() if k in _add_chunk_keys
            }
            if not len(inserting_chunks):
                logger.warning("All chunks are already in the storage")
                return
            logger.info(f"[New Chunks] inserting {len(inserting_chunks)} chunks")

            await self.chunks_vdb.upsert(inserting_chunks)

            logger.info("[Entity Extraction]...")
            maybe_new_kg = await extract_entities(
                inserting_chunks,
                knowledge_graph_inst=self.chunk_entity_relation_graph,
                entity_vdb=self.entities_vdb,
                hyperedge_vdb=self.hyperedges_vdb,
                global_config=asdict(self),
            )
            if maybe_new_kg is None:
                logger.warning("No new hyperedges and entities found")
                return
            self.chunk_entity_relation_graph = maybe_new_kg

            await self.full_docs.upsert(new_docs)
            await self.text_chunks.upsert(inserting_chunks)
        finally:
            if update_storage:
                await self._insert_done()

    async def _insert_done(self):
        tasks = []
        for storage_inst in [
            self.full_docs,
            self.text_chunks,
            self.llm_response_cache,
            self.entities_vdb,
            self.image_entities_vdb,   # ✅ 新增：保存图片向量库
            self.hyperedges_vdb,
            self.chunks_vdb,
            self.chunk_entity_relation_graph,
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)

    def insert_custom_kg(self, custom_kg: dict):
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.ainsert_custom_kg(custom_kg))

    async def ainsert_custom_kg(self, custom_kg: dict):
        update_storage = False
        try:
            # Insert chunks into vector storage
            all_chunks_data = {}
            chunk_to_source_map = {}
            for chunk_data in custom_kg.get("chunks", []):
                chunk_content = chunk_data["content"]
                source_id = chunk_data["source_id"]
                chunk_id = compute_mdhash_id(chunk_content.strip(), prefix="chunk-")

                chunk_entry = {"content": chunk_content.strip(), "source_id": source_id}
                all_chunks_data[chunk_id] = chunk_entry
                chunk_to_source_map[source_id] = chunk_id
                update_storage = True

            if self.chunks_vdb is not None and all_chunks_data:
                await self.chunks_vdb.upsert(all_chunks_data)
            if self.text_chunks is not None and all_chunks_data:
                await self.text_chunks.upsert(all_chunks_data)

            # Insert entities into knowledge graph
            all_entities_data = []
            for entity_data in custom_kg.get("entities", []):
                entity_name = f'"{entity_data["entity_name"].upper()}"'
                entity_type = entity_data.get("entity_type", "UNKNOWN")
                description = entity_data.get("description", "No description provided")
                # source_id = entity_data["source_id"]
                source_chunk_id = entity_data.get("source_id", "UNKNOWN")
                source_id = chunk_to_source_map.get(source_chunk_id, "UNKNOWN")

                # Log if source_id is UNKNOWN
                if source_id == "UNKNOWN":
                    logger.warning(
                        f"Entity '{entity_name}' has an UNKNOWN source_id. Please check the source mapping."
                    )

                # Prepare node data
                node_data = {
                    "entity_type": entity_type,
                    "description": description,
                    "source_id": source_id,
                }
                # Insert node data into the knowledge graph
                await self.chunk_entity_relation_graph.upsert_node(
                    entity_name, node_data=node_data
                )
                node_data["entity_name"] = entity_name
                all_entities_data.append(node_data)
                update_storage = True

            # Insert relationships into knowledge graph
            all_relationships_data = []
            for relationship_data in custom_kg.get("relationships", []):
                src_id = f'"{relationship_data["src_id"].upper()}"'
                tgt_id = f'"{relationship_data["tgt_id"].upper()}"'
                description = relationship_data["description"]
                keywords = relationship_data["keywords"]
                weight = relationship_data.get("weight", 1.0)
                # source_id = relationship_data["source_id"]
                source_chunk_id = relationship_data.get("source_id", "UNKNOWN")
                source_id = chunk_to_source_map.get(source_chunk_id, "UNKNOWN")

                # Log if source_id is UNKNOWN
                if source_id == "UNKNOWN":
                    logger.warning(
                        f"Relationship from '{src_id}' to '{tgt_id}' has an UNKNOWN source_id. Please check the source mapping."
                    )

                # Check if nodes exist in the knowledge graph
                for need_insert_id in [src_id, tgt_id]:
                    if not (
                        await self.chunk_entity_relation_graph.has_node(need_insert_id)
                    ):
                        await self.chunk_entity_relation_graph.upsert_node(
                            need_insert_id,
                            node_data={
                                "source_id": source_id,
                                "description": "UNKNOWN",
                                "entity_type": "UNKNOWN",
                            },
                        )

                # Insert edge into the knowledge graph
                await self.chunk_entity_relation_graph.upsert_edge(
                    src_id,
                    tgt_id,
                    edge_data={
                        "weight": weight,
                        "description": description,
                        "keywords": keywords,
                        "source_id": source_id,
                    },
                )
                edge_data = {
                    "src_id": src_id,
                    "tgt_id": tgt_id,
                    "description": description,
                    "keywords": keywords,
                }
                all_relationships_data.append(edge_data)
                update_storage = True

            # Insert entities into vector storage if needed
            if self.entities_vdb is not None:
                data_for_vdb = {
                    compute_mdhash_id(dp["entity_name"], prefix="ent-"): {
                        "content": dp["entity_name"] + dp["description"],
                        "entity_name": dp["entity_name"],
                    }
                    for dp in all_entities_data
                }
                await self.entities_vdb.upsert(data_for_vdb)

            # Insert relationships into vector storage if needed
            if self.hyperedges_vdb is not None:
                data_for_vdb = {
                    compute_mdhash_id(dp["src_id"] + dp["tgt_id"], prefix="rel-"): {
                        "src_id": dp["src_id"],
                        "tgt_id": dp["tgt_id"],
                        "content": dp["keywords"]
                        + dp["src_id"]
                        + dp["tgt_id"]
                        + dp["description"],
                    }
                    for dp in all_relationships_data
                }
                await self.hyperedges_vdb.upsert(data_for_vdb)
        finally:
            if update_storage:
                await self._insert_done()

    def query(self, query: str, param: QueryParam = QueryParam()):
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.aquery(query, param))

    # ==========================================将图片修改为模型能够看懂的格式=================================================

    async def aquery(self, query: str, param: QueryParam = QueryParam()):

        USE_VISION = False  # 结构消融实验：先禁用视觉增强，保证对比公平

        # ------------------------------------------------------------------
        # 1. 第一阶段：先运行原有的文本 RAG (Text-Only Retrieval)
        # ------------------------------------------------------------------
        text_response = ""
        if param.mode in ["hybrid", "local", "global"]:
            # ✅ 修改点 1：显式传递 image_entities_vdb 和 clip_encoder
            text_response = await kg_query(
                query,
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.hyperedges_vdb,
                self.text_chunks,
                param,
                asdict(self), # global_config 依然传，但里面存的是字典化的 vdb
                hashing_kv=self.llm_response_cache,
                # 👇 新增这两个参数，传真正的对象实例
                image_entities_vdb=getattr(self, "image_entities_vdb", None),
                clip_encoder=getattr(self, "clip_image_encoder", None)
            )
        else:
            # 兜底：不认识的 mode 也当 hybrid 处理
            param.mode = "hybrid"
            text_response = await kg_query(
                query,
                self.chunk_entity_relation_graph,
                self.entities_vdb,
                self.hyperedges_vdb,
                self.text_chunks,
                param,
                asdict(self), # global_config 依然传，但里面存的是字典化的 vdb
                hashing_kv=self.llm_response_cache,
                # 👇 新增这两个参数，传真正的对象实例
                image_entities_vdb=getattr(self, "image_entities_vdb", None),
                clip_encoder=getattr(self, "clip_image_encoder", None)
            )
        if getattr(param, "only_need_context", False):
            await self._query_done()
            return text_response
        # ------------------------------------------------------------------
        # 2. 第二阶段：多模态视觉增强 (Visual Enhancement)
        # ------------------------------------------------------------------
        # 检查是否配置了 CLIP 和图片库
        clip_encoder = getattr(self, "clip_image_encoder", None) or self.addon_params.get("clip_encoder")
        image_vdb = getattr(self, "image_entities_vdb", None) or self.addon_params.get("image_entities_vdb")

        # 如果开启了多模态功能
        if USE_VISION and clip_encoder and image_vdb:
            try:
        # if clip_encoder and image_vdb:   # 先禁用Vision
        #     try:
                # =========================================================
                # 🔥 最终修复 v2：智能路径匹配 + 调试打印
                # =========================================================
                
                # 1. 算向量
                query_vec_numpy = clip_encoder.encode_text(query)
                
                # 2. 查库
                raw_results = image_vdb._client.query(
                    query=query_vec_numpy,
                    top_k=3,
                    better_than_threshold=image_vdb.cosine_better_than_threshold
                )
                
                # 3. 格式化
                image_results = [
                    {**dp, "id": dp["__id__"], "distance": dp["__metrics__"]}
                    for dp in raw_results
                ]
                
                # 4. 智能匹配文件路径 (暴力搜索版)
                retrieved_paths = []
                
                # 🔴 1. 您的真实绝对路径 (请确保这里没写错)
                TRUE_IMAGE_DIR = os.getenv("ES_IMAGE_DIR", "images")
                
                # 🔴 2. 获取目录下所有真实存在的文件名 (建立缓存)
                try:
                    if not hasattr(self, "_cached_image_files"):
                        self._cached_image_files = os.listdir(TRUE_IMAGE_DIR)
                        print(f"📂 [RAG初始化] 已加载 {len(self._cached_image_files)} 张图片的文件名列表")
                    all_files = self._cached_image_files
                except Exception as e:
                    print(f"❌ [RAG错误] 无法读取目录 {TRUE_IMAGE_DIR}: {e}")
                    all_files = []

                for res in image_results:
                    raw_id = res['id'].replace('"', '') # e.g., IMG-1619.JPEG
                    
                    # 提取纯数字 ID (这是最可靠的特征)
                    # 比如从 "IMG-1619.JPEG" 中提取出 "1619"
                    clean_id_num = raw_id.replace('IMG-', '').replace('img-', '').split('.')[0]
                    
                    found_path = None
                    
                    # 🔴 3. 暴力匹配：谁的名字里包含这个数字，就是谁
                    # 这能匹配到 "1619.jpeg.jpg", "IMG-1619.png", "1619.JPEG" 等任何变体
                    for filename in all_files:
                        if clean_id_num in filename:
                            # 严格一点，防止 "1619" 匹配到 "11619"
                            # 检查是否以该数字开头，或者包含 "IMG-数字"
                            if filename.startswith(clean_id_num) or \
                               f"IMG-{clean_id_num}" in filename or \
                               f"img-{clean_id_num}" in filename:
                                
                                found_path = os.path.join(TRUE_IMAGE_DIR, filename)
                                # print(f"   ✅ [模糊命中] ID={raw_id} -> 文件={filename}")
                                break
                    
                    if found_path:
                        retrieved_paths.append(found_path)
                    else:
                        print(f"⚠️ [RAG警告] 找遍了文件夹也没发现包含 '{clean_id_num}' 的图片")                
                # 5. 视觉生成
                if retrieved_paths:
                    print(f"✨ [Multimodal] 锁定 {len(retrieved_paths)} 张图片...")
                    
                    # 👇 显式获取 Key
                    api_key = os.environ.get("OPENAI_API_KEY")
                    base_url = os.environ.get("OPENAI_BASE_URL")

                    if not api_key:
                        print("⚠️ 未找到 OPENAI_API_KEY") # 调试打印
                    
                    final_response = await generate_with_vision(
                        query=query,
                        context_text=f"Text-RAG Answer: {text_response}", 
                        image_paths=retrieved_paths,
                        api_key=api_key,   # 👈 必须传进去
                        base_url=base_url, # 👈 必须传进去
                        model="gpt-4o-mini"
                    )
                    await self._query_done()
                    return final_response
                else:
                    print("⚠️ [Multimodal] 未找到任何有效图片路径，退回纯文本模式。")
            
            except Exception as e:
                import traceback
                print(f"⚠️ [Vision Error] 视觉模块出错: {e}")
                traceback.print_exc()
        # ------------------------------------------------------------------
        # 3. 如果没找到图，或者没开多模态，直接返回文本答案
        # ------------------------------------------------------------------
        await self._query_done()
        return text_response
    # ================================================================================================================

    async def _query_done(self):
        tasks = []
        for storage_inst in [self.llm_response_cache]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)

    def delete_by_entity(self, entity_name: str):
        loop = always_get_an_event_loop()
        return loop.run_until_complete(self.adelete_by_entity(entity_name))

    async def adelete_by_entity(self, entity_name: str):
        entity_name = f'"{entity_name.upper()}"'

        try:
            await self.entities_vdb.delete_entity(entity_name)
            await self.hyperedges_vdb.delete_relation(entity_name)
            await self.chunk_entity_relation_graph.delete_node(entity_name)

            logger.info(
                f"Entity '{entity_name}' and its relationships have been deleted."
            )
            await self._delete_by_entity_done()
        except Exception as e:
            logger.error(f"Error while deleting entity '{entity_name}': {e}")

    async def _delete_by_entity_done(self):
        tasks = []
        for storage_inst in [
            self.entities_vdb,
            self.hyperedges_vdb,
            self.chunk_entity_relation_graph,
        ]:
            if storage_inst is None:
                continue
            tasks.append(cast(StorageNameSpace, storage_inst).index_done_callback())
        await asyncio.gather(*tasks)
