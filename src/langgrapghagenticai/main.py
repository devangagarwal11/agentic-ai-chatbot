import streamlit as st

from src.langgrapghagenticai.ui.streamlitui.loadui import LoadStreamlitUI
from src.langgrapghagenticai.LLMS.groqllm import GroqLLM
from src.langgrapghagenticai.graph.graph_builder import GraphBuilder
from src.langgrapghagenticai.ui.streamlitui.display_result import DisplayResultStreamlit

def load_langgraph_agenticai_app():
    """
    Loads and runs the LangGraph AgenticAI application with Streamlit UI.
    This function initializes the UI, handles user input, configures the LLM model,
    sets up the graph based on the selected use case, and displays the output while 
    implementing exception handling for robustness.
    """

    ##Load ui
    ui=LoadStreamlitUI()
    user_input=ui.load_streamlit_ui()

    if not user_input:
        st.error("Error: Failed to load user input from UI")
        return 
    
    user_message=st.chat_input("Enter Your message:")

    if user_message:
        try:
            ##Configue llms
            obj_llm_config=GroqLLM(user_controls_input=user_input)
            model=obj_llm_config.get_llm_model()

            if not model:
                st.error("Error: LLM model cannot be initialized")
                return
            
            usecase=user_input.get("selected_usecase")

            if not usecase:
                st.error("Error: No use case selected")
                return
            
            ## Graph Builder
            graph_builder=GraphBuilder(model=model)

            try:
                graph=graph_builder.setup_graph(usecase) ## that means based on usecase which func to call if basic chatbot call that respective function
                DisplayResultStreamlit(usecase=usecase,graph=graph,user_message=user_message).display_result_on_ui()
            except Exception as e:
                st.error(f"Graph setup failed - {e}")
                return
            
        except Exception as e:
            print("Error from load_langgraph_agenticai_app function"+e)
            return