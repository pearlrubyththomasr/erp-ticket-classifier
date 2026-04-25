import streamlit as st
from app.inference import TicketResolver
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize resolver (cached by Streamlit)
@st.cache_resource
def get_resolver():
    """Get cached TicketResolver instance."""
    try:
        return TicketResolver()
    except Exception as e:
        logger.error(f"Failed to initialize resolver: {e}")
        st.error(f"❌ Failed to initialize the application: {e}")
        st.stop()

resolver = get_resolver()

st.title("📊 ERP Ticket Classifier & Resolver")

query = st.text_area("Enter your ERP issue", height=100, placeholder="Describe the ERP problem...")

if st.button("Resolve Ticket", type="primary"):
    if not query.strip():
        st.error("❌ Please enter an ERP issue description")
    else:
        try:
            with st.spinner("🔄 Analyzing ticket..."):
                result = resolver.resolve(query)

            # Display classification results
            st.success("✅ Ticket analyzed successfully!")
            if result["confidence"] < 0.5:
                st.warning("⚠️ Low confidence result. Consider reviewing the ticket manually.")

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("🔍 Classification")
                st.metric("Module", result["module"])
                st.metric("Confidence", f"{result['confidence']:.1%}")

            with col2:
                st.subheader("� Similar Issues")
                if result.get("similar_issues") and len(result["similar_issues"]) > 0:
                    st.info("💡 Found similar issues from the knowledge base:")
                    for i, issue in enumerate(result["similar_issues"], 1):
                        with st.expander(f"Issue {i}: {issue.get('text', 'N/A')}"):
                            st.write(f"**Module:** {issue.get('module', 'Unknown')}")
                            if 'text' in issue:
                                st.write(f"**Description:** {issue['text']}")
                else:
                    st.warning("No similar issues found in the knowledge base")

        except ValueError as e:
            st.error(f"❌ Invalid input: {e}")
        except FileNotFoundError as e:
            st.error(f"❌ Model files missing: {e}")
            st.info("💡 Try running the setup scripts: `python scripts/generate_data.py` and `python scripts/build_index.py`")
        except RuntimeError as e:
            st.error(f"❌ Processing error: {e}")
        except Exception as e:
            logger.error(f"Unexpected error: {e}", exc_info=True)
            st.error(f"❌ An unexpected error occurred: {str(e)}")

# Footer
st.markdown("---")
st.markdown("*Built with Streamlit, FAISS, and Hugging Face Transformers*")