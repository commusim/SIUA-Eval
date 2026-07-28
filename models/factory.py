# models/factory.py
from configs.default_config import CONFIG

def get_chat_backend(config=None):
    """
    获取Chat后端（统一配置）
    支持local和api模式，统一使用model_config
    """
    if not config:
        config = CONFIG
    mode = config["backend_mode"]
    print(mode)
    model_cfg = config["model_config"]
    bs = config["inference"]["local_chat_batch_size"]
    workers = config["inference"]["api_max_workers"]

    if mode == "local":
        from .local_models import LocalChat
        return LocalChat(model_cfg["vl_model_name"], batch_size=bs)
    else:  # api mode
        from .api_models import ApiChat
        return ApiChat(
            model_cfg["base_url"],
            model_cfg["api_key"],
            model_cfg["vl_model_name"],
            max_workers=workers
        )


def get_edit_backend(config=None):
    """
    获取Edit后端（统一配置）
    支持local和api模式，统一使用model_config
    """
    if not config:
        config = CONFIG
    mode = config["backend_mode"]
    model_cfg = config["model_config"]
    bs = config["inference"]["local_edit_batch_size"]
    workers = config["inference"]["api_max_workers"]

    if mode == "local":
        from .local_models import LocalEdit
        return LocalEdit(model_cfg["edit_model_name"], batch_size=bs)
    else:  # api mode
        from .api_models import ApiEdit
        return ApiEdit(
            model_cfg["base_url"],
            model_cfg["api_key"],
            model_cfg["edit_model_name"],
            max_workers=workers
        )


def create_chat_backend():
    """别名，向后兼容"""
    return get_chat_backend()


def create_edit_backend():
    """别名，向后兼容"""
    return get_edit_backend()