import dotenv

# Load environment variables (e.g., GROQ_API_KEY, TAVILY_API_KEY) from a .env file
dotenv.load_dotenv()
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain_tavily import TavilySearch

# Instantiate the Tavily web-search tool.
# Requires a TAVILY_API_KEY environment variable to be set.
search_tool = TavilySearch()


class User(BaseModel):
    """
    Pydantic schema defining the structured output we want to extract
    from the web search results.
    """
    first_name: str = Field(description="First name")
    last_name: str = Field(description="Last name")
    age: str = Field(description="Age")
    job: str = Field(description="Job")
    company_name: str = Field(description="Company name")


class Agent:
    """
    A conversational agent that searches the web for a person and then
    extracts their details into a structured `User` object.
    """

    def __init__(self):
        """
        Initializes the base LLM, the structured LLM, the conversation
        history, and the tool-enabled agent.
        """
        self.iteration = 0

        # 1. Base LLM for the Agent (Tool Calling)
        # Temperature 0.1 keeps responses mostly deterministic.
        self.llm = ChatGroq(
            model='openai/gpt-oss-20b',
            temperature=0.1
        )

        # 2. Structured LLM for the final extraction
        # Wraps the base LLM so that its output is forced to match the `User` JSON schema.
        self.structured_llm = self.llm.with_structured_output(User, method='json_schema')

        # Conversation history, seeded with a system instruction that tells the
        # model its role and how to behave when using tools.
        self.messages = [
            SystemMessage(content='You are a search engine and you only search people on web. '
                                  'Give short answers, use the provided tools whenever needed')
        ]

        # 3. Build the agent with the BASE LLM (so it can call tools)
        # We intentionally use `self.llm` (not `self.structured_llm`) here because
        # agents need freedom to output tool-call syntax rather than a fixed JSON schema.
        self.agent = create_agent(
            model=self.llm,
            tools=[search_tool]
        )

    def chat(self):
        """
        Starts the interactive chat loop: prompts the user for a name,
        runs the search agent, and then extracts structured data from the reply.
        """
        while True:
            self.iteration += 1
            # Prompt user for input; strip whitespace to clean the query.
            user_input = input('Specify the name of person to be searched: (type "q" to terminate): ').strip()

            # Exit condition: user types 'q'.
            if user_input.lower() == 'q':
                print('Good luck')
                break

            # Add the user's query to the conversation history.
            self.messages.append(HumanMessage(content=user_input))

            # Step 1: Agent performs the search and returns text.
            # The agent decides whether to call the Tavily tool and produces a final text answer.
            response = self.agent.invoke({"messages": self.messages})
            agent_reply = response["messages"][-1].content

            print("\n--- Agent Raw Response ---")
            print(agent_reply)

            # Step 2: Pass the agent's gathered text into the structured LLM to extract the User details.
            # The prompt explicitly instructs the model to leave missing fields blank.
            try:
                structured_response = self.structured_llm.invoke(
                    f"Extract the user details from the following text. If a field is missing, leave it blank:\n\n{agent_reply}"
                )
                print("\n--- Structured Output ---")
                print(structured_response)
            except Exception as e:
                # Handle any parsing/validation errors gracefully.
                print(f"\nFailed to parse structured output: {e}")

            # Add the agent's response to the history so the next turn has context.
            self.messages.append(response["messages"][-1])


def main():
    """
    Entry point: creates the Agent and starts the chat loop.
    """
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()