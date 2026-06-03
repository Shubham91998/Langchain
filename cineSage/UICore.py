from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser
from langchain_mistralai import ChatMistralAI
import streamlit as st

load_dotenv()

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="🎬 CineSage",
    page_icon="🎥",
    layout="centered"
)

# ---------------- CUSTOM CSS ---------------- #
st.markdown("""
<style>
.main {
    padding-top: 1rem;
}

.title {
    text-align: center;
    font-size: 3rem;
    font-weight: bold;
    color: #ff4b4b;
}

.subtitle {
    text-align: center;
    color: #888;
    margin-bottom: 30px;
}

.movie-card {
    background-color: #1e1e1e;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #333;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ---------------- #
st.markdown('<div class="title">🎬 CineSage</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">AI Powered Movie Information Extractor</div>',
    unsafe_allow_html=True
)

# ---------------- MODEL ---------------- #
model = ChatMistralAI(model="mistral-small-2506")

class Movie(BaseModel):
    title: str
    release_year: Optional[int] = None
    genre: List[str]
    director: Optional[str] = None
    cast: List[str]
    rating: Optional[float] = None
    summary: str

parser = PydanticOutputParser(pydantic_object=Movie)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Extract movie information from the paragraph.\n{format_instructions}",
        ),
        ("human", "{paragraph}"),
    ]
)

# ---------------- INPUT ---------------- #
paragraph = st.text_area(
    "🎥 Enter Movie Description",
    height=200,
    placeholder="Example: Interstellar is a 2014 science fiction film directed by Christopher Nolan..."
)

# ---------------- BUTTON ---------------- #
if st.button("✨ Extract Information", use_container_width=True):

    if paragraph.strip():

        with st.spinner("Analyzing Movie..."):

            final_prompt = prompt.invoke(
                {
                    "paragraph": paragraph,
                    "format_instructions": parser.get_format_instructions(),
                }
            )

            response = model.invoke(final_prompt)

            movie_data = parser.parse(response.content)

        st.success("Movie Information Extracted Successfully!")

        st.markdown("---")

        st.markdown(f"## 🎬 {movie_data.title}")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("📅 Release Year", movie_data.release_year)

        with col2:
            st.metric("⭐ Rating", movie_data.rating)

        st.markdown("### 🎭 Genre")
        st.write(", ".join(movie_data.genre))

        st.markdown("### 🎬 Director")
        st.write(movie_data.director)

        st.markdown("### 👥 Cast")
        for actor in movie_data.cast:
            st.write(f"• {actor}")

        st.markdown("### 📝 Summary")
        st.info(movie_data.summary)

    else:
        st.warning("Please enter a movie paragraph.")