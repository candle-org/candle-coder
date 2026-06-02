def greeting(name: str, excited: bool = False) -> str:
    message = f"Hello, {name}"
    if excited:
        return message + "!"
    return message
