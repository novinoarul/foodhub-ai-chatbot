
import streamlit as st
import re

from langchain_core.messages import HumanMessage

from foodhub_backend import (
    chat_agent,
    AGENT_RECURSION_LIMIT
)


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="FoodHub Customer Support",
    page_icon="🍔",
    layout="centered"
)


# --------------------------------------------------
# 2. Basic styling
# --------------------------------------------------

st.markdown("""
<style>
    .block-container {
        max-width: 850px;
        padding-top: 2rem;
    }

    .foodhub-subtitle {
        color: #777777;
        font-size: 15px;
        margin-top: -12px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. Header
# --------------------------------------------------

st.title("🍔 FoodHub")
st.markdown(
    '<p class="foodhub-subtitle">'
    'Good Food. Delivered with Trust. '
    '| Customer Support'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# 4. Initialize session state
# --------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": (
                "Hello! Welcome to FoodHub Customer Support. "
                "How can I help you today?"
            )
        }
    ]

if "agent_messages" not in st.session_state:
    st.session_state.agent_messages = []

if "active_order_id" not in st.session_state:
    st.session_state.active_order_id = None


# --------------------------------------------------
# 6. Clear conversation
# --------------------------------------------------

if st.button("Clear chat", type="secondary"):

    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": (
                "Hello! Welcome to FoodHub Customer Support. "
                "How can I help you today?"
            )
        }
    ]

    st.session_state.agent_messages = []
    st.session_state.active_order_id = None

    st.rerun()


# --------------------------------------------------
# 7. Display conversation history
# --------------------------------------------------

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# --------------------------------------------------
# 8. Customer input
# --------------------------------------------------

user_query = st.chat_input(
    "Ask me about your FoodHub order..."
)


# --------------------------------------------------
# 9. Process customer query
# --------------------------------------------------

if user_query:

    # Display customer message
    st.session_state.chat_history.append(
        {
            "role": "user",
            "content": user_query
        }
    )

    with st.chat_message("user"):
        st.markdown(user_query)

    contextual_query = user_query

    # Preserve the existing agent conversation
    previous_messages = list(
        st.session_state.agent_messages
    )

    current_messages = previous_messages + [
        HumanMessage(content=contextual_query)
    ]

    # Invoke LangGraph Chat Agent
    with st.chat_message("assistant"):

        with st.spinner("FoodHub is processing your request..."):

            try:

                result = chat_agent.invoke(
                    {
                        "messages": current_messages
                    },
                    config={
                        "recursion_limit": AGENT_RECURSION_LIMIT
                    }
                )

                # Preserve complete agent history,
                # including tool calls and tool responses
                st.session_state.agent_messages = (
                    result["messages"]
                )

                final_response = (
                    result["messages"][-1].content
                )

                if isinstance(final_response, list):
                    final_response = str(final_response)

                if not final_response or not str(final_response).strip():
                    raise ValueError(
                        "Chat Agent returned an empty response."
                    )

                st.markdown(final_response)

                # Save customer-facing response
                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": str(final_response)
                    }
                )

            except Exception as e:

                # Do not lose previous conversation history
                st.session_state.agent_messages = (
                    previous_messages
                )

                error_response = (
                    "Sorry, we are currently unable to "
                    "process your request. Please try again."
                )

                st.markdown(error_response)

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": error_response
                    }
                )

                print(
                    f"[Chat Agent Error] "
                    f"{type(e).__name__}: {e}"
                )
