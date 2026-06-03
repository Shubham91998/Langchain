from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser
from langchain_mistralai import ChatMistralAI

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

load_dotenv()

# --------------------------------------------------
# Console
# --------------------------------------------------

console = Console()

# --------------------------------------------------
# Welcome Screen
# --------------------------------------------------

console.print(
    Panel.fit(
        "[bold cyan]🎬 CineSage[/bold cyan]\n"
        "[green]AI Movie Information Extractor[/green]",
        border_style="blue"
    )
)

# --------------------------------------------------
# Model
# --------------------------------------------------

model = ChatMistralAI(
    model="mistral-small-2506"
)

# --------------------------------------------------
# Pydantic Model
# --------------------------------------------------

class Movie(BaseModel):
    title: str
    release_year: Optional[int] = None
    genre: List[str]
    director: Optional[str] = None
    cast: List[str]
    rating: Optional[float] = None
    summary: str

# --------------------------------------------------
# Parser
# --------------------------------------------------

parser = PydanticOutputParser(
    pydantic_object=Movie
)

# --------------------------------------------------
# Prompt
# --------------------------------------------------

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are an expert movie information extraction system.

Extract:
- title
- release_year
- genre
- director
- cast
- rating
- summary

If information is missing, return null.

{format_instructions}
            """
        ),
        (
            "human",
            "{paragraph}"
        )
    ]
)

# --------------------------------------------------
# Input
# --------------------------------------------------

console.print()
para = console.input(
    "[bold yellow]🎥 Enter Movie Description:[/bold yellow]\n"
)

# --------------------------------------------------
# Invoke Prompt
# --------------------------------------------------

final_prompt = prompt.invoke(
    {
        "paragraph": para,
        "format_instructions":
        parser.get_format_instructions()
    }
)

# --------------------------------------------------
# LLM Call
# --------------------------------------------------

with console.status(
    "[bold green]Analyzing movie...[/bold green]"
):
    response = model.invoke(final_prompt)

movie_data = parser.parse(
    response.content
)

# --------------------------------------------------
# Movie Info Table
# --------------------------------------------------

table = Table(
    title="🎬 Movie Details",
    box=box.ROUNDED,
    border_style="cyan"
)

table.add_column(
    "Field",
    style="bold yellow"
)

table.add_column(
    "Value",
    style="white"
)

table.add_row(
    "Title",
    str(movie_data.title)
)

table.add_row(
    "Release Year",
    str(movie_data.release_year)
)

table.add_row(
    "Genre",
    ", ".join(movie_data.genre)
)

table.add_row(
    "Director",
    str(movie_data.director)
)

table.add_row(
    "Rating",
    str(movie_data.rating)
)

console.print()
console.print(table)

# --------------------------------------------------
# Cast
# --------------------------------------------------

cast_text = "\n".join(
    f"• {actor}"
    for actor in movie_data.cast
)

console.print(
    Panel(
        cast_text,
        title="👥 Cast",
        border_style="magenta"
    )
)

# --------------------------------------------------
# Summary
# --------------------------------------------------

console.print(
    Panel(
        movie_data.summary,
        title="📝 Summary",
        border_style="green"
    )
)

console.print(
    "\n[bold green]✅ Extraction Complete![/bold green]"
)