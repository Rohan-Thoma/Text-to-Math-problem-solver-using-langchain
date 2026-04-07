import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import Tool
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_community.callbacks import StreamlitCallbackHandler
from dotenv import load_dotenv
import numexpr
import os 

load_dotenv()

# Get API Key from environment or sidebar
default_api_key = os.getenv("GROQ_API_KEY")

## Set up the Streamlit app
st.set_page_config(page_title="Text To Math Problem Solver And Data Search Assistant", page_icon="🧮")
st.title("Text To Math Problem Solver Using Groq")

groq_api_key = st.sidebar.text_input(label="Groq API Key", type="password", value=default_api_key)

if not groq_api_key:
    st.info("Please add your Groq API key to continue")
    st.stop()

# Initialize the LLM (Using a Groq model optimized for tool calling)
llm = ChatGroq(model="qwen/qwen3-32b", groq_api_key=groq_api_key)

## 1. Initializing the Wikipedia Tool
wikipedia_wrapper = WikipediaAPIWrapper()
wikipedia_tool = Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run,
    description="A tool for searching the Internet to find various information on the topics mentioned."
)

## 2. Initialize the Math Tool (Replacing deprecated LLMMathChain)
def calculate(expression: str) -> str:
    """Evaluates mathematical expressions safely using numexpr."""
    try:
        return str(numexpr.evaluate(expression))
    except Exception as e:
        return f"Error evaluating expression: {e}"

calculator_tool = Tool(
    name="Calculator",
    func=calculate,
    description="A tool for answering math related questions. Only input standard mathematical expressions (e.g., '12 + 25 * 2')."
)

## 3. Reasoning Tool (Replacing deprecated LLMChain with modern LCEL)
reasoning_prompt = PromptTemplate.from_template("""
You are an agent tasked with solving users' mathematical questions. Logically arrive at the solution, 
provide a detailed explanation, and display it point-wise for the question below.
Question: {question}
Answer:
""")

# Modern LCEL syntax: prompt | llm
reasoning_chain = reasoning_prompt | llm

def reasoning_func(question: str) -> str:
    # .invoke() returns an AIMessage, so we extract the .content
    return reasoning_chain.invoke({"question": question}).content

reasoning_tool = Tool(
    name="Reasoning_Tool",
    func=reasoning_func,
    description="A tool for answering logic-based and complex reasoning questions."
)

## Combine all the tools
tools = [wikipedia_tool, calculator_tool, reasoning_tool]

## Initialize the modern Agent
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful mathematical assistant. Use your tools to search Wikipedia, calculate math expressions, or reason through complex word problems."),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# Use create_tool_calling_agent which is the modern standard for models like Groq's Llama/Qwen
agent = create_tool_calling_agent(llm, tools, prompt)
assistant_agent = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi, I'm a Math chatbot who can answer all your math questions!"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])

## Let's start the interaction
default_question = "I have 5 bananas and 7 grapes. I eat 2 bananas and give away 3 grapes. Then I buy a dozen apples and 2 packs of blueberries. Each pack of blueberries contains 25 berries. How many total pieces of fruit do I have at the end?"
question = st.text_area("Enter your question:", value=default_question)

if st.button("Find my answer"):
    if question:
        with st.spinner("Generating response..."):
            st.session_state.messages.append({"role": "user", "content": question})
            st.chat_message("user").write(question)

            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
            
            try:
                # Modern agents use 'input' rather than passing a raw string
                response = assistant_agent.invoke(
                    {"input": question},
                    config={"callbacks": [st_cb]}
                )
                output = response["output"]
                
                st.session_state.messages.append({'role': 'assistant', "content": output})
                st.write('### Response:')
                st.success(output)
            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        st.warning("Please enter a question.")