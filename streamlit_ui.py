from dotenv import load_dotenv
import os

load_dotenv()

import asyncio
from typing import Literal, TypedDict
import streamlit as st
from supabase import Client
from openai import AsyncOpenAI

# Langfuse v3 Imports
from langfuse import observe

from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    UserPromptPart,
    TextPart
)
from adesso_expert import pydantic_ai_expert, PydanticAIDeps

# AsyncOpenAI Client für Embeddings über AI Hub
openai_client = AsyncOpenAI(
    api_key=os.getenv("AI_HUB_API_KEY"),
    base_url=os.getenv("AI_HUB_BASE_URL")
)

supabase: Client = Client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_SERVICE_KEY")
)

class ChatMessage(TypedDict):
    role: Literal['user', 'model']
    timestamp: str
    content: str

def display_message_part(part):
    if part.part_kind == 'system-prompt':
        with st.chat_message("system"):
            st.markdown(f"**System**: {part.content}")
    elif part.part_kind == 'user-prompt':
        with st.chat_message("user"):
            st.markdown(part.content)
    elif part.part_kind == 'text':
        with st.chat_message("assistant"):
            st.markdown(part.content)          


@observe(name="adesso_rag_chat")
async def run_agent_with_streaming(user_input: str):
    deps = PydanticAIDeps(
        supabase=supabase,
        openai_client=openai_client
    )

    async with pydantic_ai_expert.run_stream(
        user_input,
        deps=deps,
        message_history=st.session_state.messages[:-1],
    ) as result:
        partial_text = ""
        message_placeholder = st.empty()

        async for chunk in result.stream_text(delta=True):
            partial_text += chunk
            message_placeholder.markdown(partial_text)

        filtered_messages = [
            msg for msg in result.new_messages() 
            if not (hasattr(msg, 'parts') and any(part.part_kind == 'user-prompt' for part in msg.parts))
        ]
        st.session_state.messages.extend(filtered_messages)

        st.session_state.messages.append(
            ModelResponse(parts=[TextPart(content=partial_text)])
        )

    # Der Return-Wert wird von @observe automatisch als Output in Langfuse erfasst
    return partial_text

async def main():
    st.title("adesso Group AI Assistant")
    st.write("Frage den Assistenten zu Dienstleistungen, Branchen und Lösungen der adesso SE.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        if isinstance(msg, ModelRequest) or isinstance(msg, ModelResponse):
            for part in msg.parts:
                display_message_part(part)

    user_input = st.chat_input("Welche Fragen hast du zu adesso?")

    if user_input:
        st.session_state.messages.append(
            ModelRequest(parts=[UserPromptPart(content=user_input)])
        )
        
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            await run_agent_with_streaming(user_input)

if __name__ == "__main__":
    asyncio.run(main())