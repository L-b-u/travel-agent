"""应用配置：基于 pydantic-settings，支持环境变量与 .env 文件。"""

from functools import lru_cache

from loguru import logger
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="travel-agent", description="服务名称")
    app_env: str = Field(default="development", description="运行环境")
    debug: bool = Field(default=False, description="调试模式")
    api_prefix: str = Field(default="/api/v1", description="API 前缀")
    host: str = Field(default="0.0.0.0", description="监听地址")
    port: int = Field(default=8000, description="监听端口")

    # ---- LLM 配置 ----
    openai_api_key: str = Field(default="", description="OpenAI API Key")
    openai_api_base: str = Field(
        default="https://api.openai.com/v1",
        description="OpenAI 兼容 API Base",
    )
    openai_model: str = Field(default="gpt-4o-mini", description="默认对话模型")
    openai_extra_body: dict = Field(
        default_factory=dict,
        description=(
            "附加请求体参数（JSON），透传给 OpenAI 兼容端点。"
            '例：DeepSeek 系思考型模型关思考 {"thinking": {"type": "disabled"}}'
        ),
    )
    openai_structured_method: str = Field(
        default="",
        description=(
            '结构化输出实现方式：留空(自动探测并记忆)；'
            '或钉死为 "function_calling" / "json_mode"（已知网关能力时可省去探测）'
        ),
    )

    # ---- 可观测性（可选）----
    # LangSmith：无需代码，设置 LANGSMITH_TRACING=true + LANGSMITH_API_KEY 即自动上报
    langfuse_public_key: str = Field(default="", description="Langfuse Public Key（留空禁用）")
    langfuse_secret_key: str = Field(default="", description="Langfuse Secret Key")
    langfuse_host: str = Field(default="https://cloud.langfuse.com", description="Langfuse 地址")

    # ---- RAG 攻略检索配置 ----
    embedding_model: str = Field(
        default="",
        description="Embedding 模型名（走 OPENAI_API_BASE；留空则仅用 BM25 词法检索）",
    )

    # ---- Travel Agent 配置 ----
    amap_api_key: str = Field(
        default="",
        description="高德地图 API Key（免费获取：https://lbs.amap.com/）",
    )
    httpx_trust_env: bool = Field(
        default=False,
        description=(
            "外部 HTTP 工具（高德/Open-Meteo）是否走系统代理。"
            "默认 False 直连：国内 API 走本机代理易超时；需代理访问外网 API 时改 true"
        ),
    )
    travel_weather_enabled: bool = Field(
        default=True,
        description="是否启用天气查询",
    )
    agent_research_enabled: bool = Field(
        default=True,
        description="研究阶段是否用 LLM Tool Calling Agent（False 则回退确定性流水线，便于对比评估）",
    )

    # ---- 结构化行程 + 约束校验（规划/校验/修订闭环）----
    plan_verify_enabled: bool = Field(
        default=False,
        description=(
            "是否启用结构化行程与约束校验闭环（规划→校验→修订→渲染）。"
            "关闭时走旧版 synthesize 直出 Markdown 的路径"
        ),
    )
    plan_llm_enabled: bool = Field(
        default=True,
        description="规划节点是否调用 LLM 生成结构化行程；False 时用规则拼装（离线可跑）",
    )
    plan_max_revise_rounds: int = Field(
        default=2,
        ge=0,
        le=5,
        description="校验未通过时的最大修订轮次（0 表示只校验不修订）",
    )

    log_level: str = Field(default="INFO", description="日志级别")


@lru_cache
def get_settings() -> Settings:
    return Settings()


def build_llm_router():
    """
    根据 Settings 构造 ModelRouter 实例。

    Returns:
        ModelRouter 实例；若未配置 API Key 则返回 None（节点将走规则兜底）。
    """
    settings = get_settings()

    if not settings.openai_api_key or settings.openai_api_key.startswith("sk-your-"):
        logger.warning(
            "未配置有效的 OPENAI_API_KEY，LLM 节点将走规则兜底路径。"
            "请在 .env 中设置 OPENAI_API_KEY / OPENAI_API_BASE / OPENAI_MODEL。"
        )
        return None

    # 延迟导入，避免无 LLM 时也要装 openai
    from app.infrastructure.llm import ModelConfig, ModelRouter

    primary = ModelConfig(
        model_id=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_api_base,
        extra=dict(settings.openai_extra_body),
    )

    logger.info("LLM 路由器已构建，主模型: {}", settings.openai_model)
    return ModelRouter([primary], structured_method=settings.openai_structured_method or None)