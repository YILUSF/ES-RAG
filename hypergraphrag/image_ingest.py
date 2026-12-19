# image_ingest.py
from PIL import Image
from typing import Union
from hypergraphrag.utils import compute_mdhash_id, logger

async def insert_image_as_entity(
    rag,
    image: Union[str, Image.Image],
    image_id: str | None = None
):
    """
    支持：
    - image: 本地图片路径 (str)
    - image: PIL.Image.Image（如 HuggingFace dataset）
    """

    if rag.clip_image_encoder is None:
        raise RuntimeError("CLIPImageEncoder 未初始化")

    # 1️⃣ 统一获取 PIL Image
    if isinstance(image, str):
        pil_img = Image.open(image).convert("RGB")
        image_id = image_id or compute_mdhash_id(image, prefix="img-")
    else:
        pil_img = image.convert("RGB")
        if image_id is None:
            raise ValueError(
                "When passing PIL Image, image_id must be provided explicitly"
            )

    # 2️⃣ CLIP 编码
    img_vec = rag.clip_image_encoder(pil_img)
    logger.info(f"[Image CLIP] vector dim = {img_vec.shape}")

    # 3️⃣ 生成图节点 ID
    node_id = f'"{image_id.upper()}"'

    # 4️⃣ 插入图结构
    node_data = dict(
        role="entity",
        entity_type="IMAGE",
        description="",
        source_id=image_id,
    )
    await rag.chunk_entity_relation_graph.upsert_node(
        node_id, node_data=node_data
    )
    logger.info(f"[Image Node] inserted node {node_id}")

    # 5️⃣ 插入向量库
    payload = {
        node_id: {
            "content": "",
            "entity_name": node_id,
        }
    }
    await rag.image_entities_vdb.upsert_with_vectors(payload, img_vec)
    logger.info(f"[Image VDB] inserted vector for {node_id}")

    # ✅ 关键：立即保存到 vdb_image_entities.json
    await rag.image_entities_vdb.index_done_callback()
    
    return node_id
