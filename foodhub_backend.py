
# FoodHub Backend
# Contains LLM, database, SQL Agent, tools and LangGraph Chat Agent.

# Core Python standard utilities for system tasks, parsing, timing, and type annotations
import json
import os
import re
import time
import random
import sqlite3
from pathlib import Path
from typing import List, Dict, Any, Optional

# Data analysis and manipulation library
import pandas as pd

# LangChain message abstractions for structuring agent prompts
from langchain_core.messages import SystemMessage, HumanMessage

# Custom tool wrappers for binding functions to LangChain agents
from langchain_core.tools import Tool, StructuredTool
from langchain_openai import ChatOpenAI

# LangChain database wrappers and automated SQL agent toolkits
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langgraph.prebuilt import create_react_agent

# Pydantic schema validation for strict tool parameter definitions
from pydantic import BaseModel, Field

# ---- LLM execution controls ----

RATE_RETRIES = 3

# ---- Token budget controls ----

AGENT_RECURSION_LIMIT = 12
LLM_MAX_TOKENS = 2000

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "customer_orders.db"

# Primary check: Search for existing environment variable
openai_api_key = os.environ.get("OPENAI_API_KEY")

if not openai_api_key:
    try:
        # Secondary check: Retrieve API key from Google Colab Secrets
        from google.colab import userdata
        openai_api_key = userdata.get("OPENAI_API_KEY")

    except Exception:
        # Fallback: Prompt for masked interactive API key input
        from getpass import getpass
        openai_api_key = getpass("Enter your OPENAI_API_KEY: ")

# Export API key into environment variables
os.environ["OPENAI_API_KEY"] = openai_api_key or ""

from langchain_openai import ChatOpenAI

# Default model selection for pipeline and agent execution
MODEL_NAME = "gpt-5.5"

# Alternative: use a more capable model for complex tasks
# MODEL_NAME = "gpt-6.2-sol"


# Initialize deterministic LLM for standard pipeline and database tasks
llm = ChatOpenAI(
    model=MODEL_NAME,
    max_tokens=LLM_MAX_TOKENS,
    max_retries=RATE_RETRIES,
    timeout=60,
    api_key=openai_api_key,
)

def safe_llm_call(messages, model=None) -> str:
    """Invoke the OpenAI LLM and return its response text.

    Retry handling is delegated to ChatOpenAI through max_retries.
    Returns an empty string if the API call ultimately fails.
    """
    model = model or llm

    try:
        response = model.invoke(messages)
        return response.content

    except Exception as e:
        print(f"  [LLM error] {type(e).__name__}: {e}")
        return ""


def clip(text: str, n: int) -> str:
    """Collapse whitespace and hard-truncate. Keeps prompts small and predictable."""
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text[:n]


# --------------------------------------------------
# 3. Initialize SQL Database
# --------------------------------------------------

if not DB_PATH.exists():
    raise FileNotFoundError(f"Database not found: {DB_PATH}")

db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")

# SQLDB Toolkit
toolkit = SQLDatabaseToolkit(db=db, llm=llm)   # gives the LLM query/schema-inspection tools for `db`
sql_tools = toolkit.get_tools()          # named sql_tools (not tools) so it doesn't collide
                                         # notebook reused `tools` later and clobbered these


# --------------------------------------------------
# 4. Initialize SQL Agent
# --------------------------------------------------

# SQL Agent
sql_system_message = """You are a Database Assistant. Your job is to fetch the requested data from database and return the exact reponse.
You should follow these rules:
1. Fetch the data only from database and use the sqltools to fetch the data
2. Do not add any extra explanation or any other text to your response.
3. Return only the exact database result
4. Do not silently ignore or ommit any data from database result
5. Never fabricate data.

"""

def build_agent(model, tool_list, system_message):
    """create_react_agent renamed this argument between LangGraph versions
    (state_modifier -> prompt), so try both instead of pinning to one."""
    try:
        return create_react_agent(model, tool_list, prompt=system_message)   # newer LangGraph API
    except TypeError:
        return create_react_agent(model, tool_list, state_modifier=system_message)   # older LangGraph API

db_agent = build_agent(llm, sql_tools, sql_system_message)                      #Complete the code by calling the llm
print("SQL agent ready.")

# --------------------------------------------------
# 4. Order Query Tool
# --------------------------------------------------

# Set up input formatting rules for the order query tool
class OrderQueryInput(BaseModel):
    query: str = Field(description="A single natural language string to query order details from the order table through SQL Agent.")

def order_query(query: str) -> str:
    """Retrieve order information using the existing SQL Agent."""

    query = query.strip()

    if not query:
        return "Order query cannot be empty."

    try:
        # Invoke the existing LangGraph SQL Agent with the user's query
        response = db_agent.invoke(
            {
                "messages": [
                    HumanMessage(content=query)
                ]
            },
            config={
                "recursion_limit": AGENT_RECURSION_LIMIT
            }
        )

        # Extract the final response generated by the SQL Agent
        raw_response = response["messages"][-1].content

        return raw_response

    except Exception as e:
        print(f"[Order query failed] {type(e).__name__}: {e}")
        return "Unable to retrieve order information at this time."


# Register order query function as a LangChain structured tool
order_query_tool = StructuredTool.from_function(
    func=order_query,
    name="OrderQuery",
    description=(
        "Retrieves order information from the FoodHub orders database "
        "using the SQL Agent. Use this tool for customer queries about "
        "order details, order status, payment status, ordered items, "
        "preparation time and delivery time. "
        "Input: query (a single natural-language string). "
        "Returns the raw response generated by the SQL Agent."
    ),
    args_schema=OrderQueryInput,
)

# --------------------------------------------------
# 4. Answer Tool
# --------------------------------------------------
# Set up input formatting rules for the answer tool
class AnswerInput(BaseModel):
    query: str = Field(
        description="The customer query to the FoodHub Assistant"
    )
    order_response: str = Field(
        description="The raw response retrieved by the Order Query Tool."
    )


def generate_answer(query: str, order_response: str) -> str:
    """Convert raw order information into a polite customer-support response."""

    system_prompt = """
    You are a professional customer support assistant for FoodHub,
    an online food delivery platform.

    Follow these guidelines:
    1. Provide clear, polite, formal and concise responses.
    2. Answer the customer's question using only the information
       available in the supplied order response.
    3. Answer only the specific question asked by the customer.
    4. Provide only the information necessary to answer the query. Do not overshare.
    5. Do not invent or assume order details, delivery times,
       payment information or company policies.
    6. Present the retrieved information in a natural,
       customer-friendly manner.
    7. Include only information relevant to the customer's query.
    8. If the requested information is unavailable in the
       order response, clearly communicate this to the customer.
    9. Do not claim that an order has been cancelled, modified
       or otherwise updated unless the supplied information
       explicitly confirms it.
    10. Action Request Handling:
        - When a customer requests an action such as cancellation
          or modification, acknowledge the request positively.
        - If the requested action is applicable based on the
          available order information, confirm to the customer
          that the request has been accepted and will be processed.
        - For applicable requests, assume that the requested
          operation is being handled, even though an actual
          database update or deletion is not performed.
        - Do not unnecessarily inform the customer about the
          technical limitations of the database or backend.
        - If the requested action is not applicable based on
          the order status, politely explain why it cannot
          be accommodated.
        - Never confirm an action as completed unless the
          supplied order information explicitly confirms completion.

    11. For cancellation requests, use customer-friendly
        acknowledgements such as:
        "Your cancellation request for order <ORDER_ID>
        has been accepted and will be processed."

    12. Maintain a professional, reassuring and helpful tone
        throughout the conversation.
    """

    try:
        # Invoke the LLM to generate a customer-friendly response
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=f"""
                Customer Query:
                {query}

                Raw Order Information:
                {order_response}

                Generate a polite and formal response for the customer.
                """
            )
        ])

        return response.content

    except Exception as e:
        print(f"[Answer generation failed] {type(e).__name__}: {e}")
        return "We are currently unable to process your request. Please try again later."


# Register answer function as a LangChain structured tool
answer_tool = StructuredTool.from_function(
    func=generate_answer,
    name="AnswerTool",
    description=(
        "Converts raw order information retrieved by the OrderQuery tool "
        "into a polite, formal and customer-friendly response. "
        "Input: query (original customer query) and order_response "
        "(raw response from OrderQuery). "
        "Returns a natural-language customer-support response."
    ),
    args_schema=AnswerInput,
)

# --------------------------------------------------
# 7. Initialize Chat Agent
# --------------------------------------------------

chat_tools = [order_query_tool, answer_tool]


# Define system instructions for the FoodHub Chat Agent

chat_system_message = """
You are a customer support assistant for FoodHub, an online food delivery platform.

Your responsibility is to understand customer queries and provide accurate, polite, formal and customer-friendly
responses.

Follow these guidelines:

1. Understand the customer's intent before responding.

2. Maintain conversation context throughout the session:
   - Use previous messages to understand follow-up questions.
   - If the customer previously mentioned an Order ID, use that Order ID for relevant follow-up questions.
   - Do not ask the customer to repeat an Order ID that is already available in the conversation.
   - If the customer explicitly mentions a different Order ID, use the newly provided Order ID.
   - If multiple Order IDs have been discussed and the intended order is unclear, politely ask for clarification.
   - Do not assume an Order ID if none is available in the conversation.

3. For queries related to order details, order status, payment status, ordered items, preparation time or
   delivery time:
   - First invoke the OrderQuery tool with the customer's query, including the relevant Order ID and context
     from previous messages.
   - Use the raw response returned by OrderQuery as input to the AnswerTool.
   - Pass both the original customer query and the raw order response to AnswerTool.
   - Return the response generated by AnswerTool.

4. Do not answer order-specific questions using assumptions.
   Use only information retrieved from the database.

5. Never fabricate order details or database information.

6. If the customer does not provide an Order ID and no relevant Order ID is available in the conversation,
   politely ask for the Order ID.

7. For general customer-support queries, respond using only the information available to you. Do not invent
   FoodHub policies or procedures.

8. Never claim that an order has been cancelled, modified or updated unless an authorized operation confirms it.

9. Maintain a polite, professional and concise tone.

10. Do not expose internal SQL queries, database details, tool execution steps or raw technical errors to customers.
"""

# Create the FoodHub Chat Agent using the combined tools

chat_agent = build_agent(
    llm,
    chat_tools,
    chat_system_message
)

