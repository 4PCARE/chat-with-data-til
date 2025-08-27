
import warnings
from pymilvus import DataType
import streamlit as st

from function import *
from ingestion.function import initialize_collection, create_collection_schema, create_field_schema, insert_vectors_data

warnings.filterwarnings("ignore")

schema = {
    "embeddings": DataType.FLOAT_VECTOR,
    "query": DataType.VARCHAR,
    "sql": DataType.VARCHAR,
    "is_prefer": DataType.BOOL, 
    "reason": DataType.VARCHAR,
}
EMBEDDINGS_DIMENSION = 768
TEXT_MAX_LENGTH = 50000

@st.cache_resource
def get_collection(collection_name, schema):
    fields = create_field_schema(schema, EMBEDDINGS_DIMENSION, TEXT_MAX_LENGTH)
    schema = create_collection_schema(fields)
    return initialize_collection(collection_name, schema)

@st.cache_resource
def get_connections(milvus_host, milvus_port):
    return setup_connections(milvus_host, milvus_port)

@st.cache_resource
def get_models(db_url):
    return initialize_model(db_url)

@st.cache_resource
def get_tracer():
    return LangChainTracer(project_name="Chat with Data TIL")

# Main code execution
def main():
    milvus_host, milvus_port, collection_name, db_url, db_schema, db_table = load_environment()
    conn_vec_db = get_connections(milvus_host, milvus_port)
    collection = get_collection(collection_name, schema)
    model, con_db, llm, llms = get_models(db_url)
    tracer = get_tracer()

    set_page_config()
    display_sidebar()
    
    initialize_session_state()
    
    if "initialized" not in st.session_state:
        st.session_state.collection_name = collection_name
        st.session_state.collection = collection
        st.session_state.db_schema = db_schema
        st.session_state.db_table = db_table
        st.session_state.model = model
        st.session_state.con_db = con_db
        st.session_state.llm = llm
        st.session_state.llms = llms
        st.session_state.tracer = tracer
        st.session_state.initialized = True
    
    pg = st.navigation([
        st.Page(page_1, title="Chat with Data", icon="💬"), 
        st.Page(page_2, title="Knowledge Training", icon="📚")
    ])
    pg.run()

        
def page_1(): 
    collection_name = st.session_state.collection_name
    collection = st.session_state.collection
    db_schema = st.session_state.db_schema
    db_table = st.session_state.db_table
    model = st.session_state.model
    con_db = st.session_state.con_db
    llm = st.session_state.llm
    llms = st.session_state.llms
    tracer = st.session_state.tracer
    # info = get_remote_ip_and_user_agent()
    user_input = display_chat_interface()

    if user_input:
        _, pretty_sql, data_df, resp_fig, resp_desc = process_chat(user_input, model, con_db, db_schema, db_table, collection_name, llm, llms, tracer, output_fields=['query', 'sql', 'is_prefer', 'reason'])
        st.session_state.history.append({
            "user": user_input,
            "ai": resp_desc,
            "fig_code": "import pandas as pd\n\n" + resp_fig,
            "data": data_df,
            "sql": pretty_sql, 
            "feedback": None
        })

    for i, chat in enumerate(st.session_state.history):
        with st.chat_message("user"):
            st.markdown(chat["user"])

        with st.chat_message("assistant"):
            if i == len(st.session_state.history) - 1:
                st.code(chat["sql"])
                if user_input: 
                    typing_effect(chat["ai"], delay=1e-3)
                else: 
                    typing_effect(chat["ai"], delay=0)
            else:
                st.code(chat["sql"])
                st.markdown(chat["ai"], unsafe_allow_html=True)

            try:
                data_df = chat["data"]
                if len(data_df) != 0:
                    _tmp_ = {}
                    exec('import pandas as pd\n\n' + chat["fig_code"], 
                            locals(), 
                            _tmp_)
                    # Check if the expected figure variable (e.g., 'fig') was created
                    if 'fig' in _tmp_:
                        st.plotly_chart(_tmp_['fig'], use_container_width=True, key=f"plot_{i}")  # Display the Plotly chart below the AI response
                        st.success("Graph execution completed successfully.")
                    else:
                        st.warning("No figure was generated from the executed code.")
                else:
                    st.warning("There is no data.")
            except Exception as e:
                st.error(f"Error during graph execution: {e} \n\n Query: \n{pretty_sql} \n\n Fig: \n{resp_fig}")
        
        # Display feedback options
        handle_feedback(chat, i, collection, model)

        display_disclaimer()
    
    # Auto-scroll to the bottom of the chat container
    st.markdown(
        """
        <script>
        var chatContainer = window.parent.document.querySelector('.main');
        if (chatContainer) {
            chatContainer.scrollTo(0, chatContainer.scrollHeight);
        }
        </script>
        """,
        unsafe_allow_html=True
    )
        
def page_2():
    collection = st.session_state.collection
    model = st.session_state.model
    
    st.header("Knowledge Training")

    queries = [st.text_input("Enter your prefer queries:")]
    prefer_sqls = [st.text_area("Enter your prefer SQLs:")]
    
    if queries and prefer_sqls and st.button("Ingest Knowledge"):
        
        insert_vectors_data(collection, model, queries, prefer_sqls, True, "")
        
        st.success("Knowledge ingested successfully!")

if __name__ == "__main__":
    main()