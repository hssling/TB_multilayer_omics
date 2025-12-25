from rich.console import Console
console = Console()

def info(msg: str): console.print(f"[bold cyan]INFO[/] {msg}")
def warn(msg: str): console.print(f"[bold yellow]WARN[/] {msg}")
def err(msg: str): console.print(f"[bold red]ERR[/] {msg}")
