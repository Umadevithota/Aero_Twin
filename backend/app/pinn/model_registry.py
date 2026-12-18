"""Keep track of the models built in this session."""
_REGISTRY = {}


def register(name: str, model) -> None:
    _REGISTRY[name] = model


def get(name: str):
    if name not in _REGISTRY:
        raise KeyError(f"No model named '{name}'. Registered: {list(_REGISTRY)}")
    return _REGISTRY[name]


def names():
    return list(_REGISTRY)
