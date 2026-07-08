llm = HuggingFaceEndpoint(
    repo_id="empero-ai/Qwythos-9B-Claude-Mythos-5-1M", 
    task="text-generation"
)
model = ChatHuggingFace(llm=llm)
def format_docs(docs):
    return "\n\n".join([doc[0][page_content] for doc in docs])
# 6. FIXED: Added the missing comma and matched the keys to the input pipeline
prompt = PromptTemplate(
    template="Given the following video transcript chunk context:\n{transcript}\n\nAnswer the question: {query}\nIf you don't find relevant information, explicitly say that you don't know.",
    input_variables=["transcript", "query"]
)
check=prompt.invoke({"transcript": format_docs(retriever), "query": "Tell me basically how everyone was killed and how it was related to this video?"})
print(check)
parser = StrOutputParser()

# Helper function to stitch retriever text blocks together


# 7. FIXED: Cleaned up the LCEL chain structure
# The keys here ('transcript' and 'query') map perfectly into the prompt keys above
Parallel_Chain = RunnableParallel({
    "transcript": retriever | format_docs, 
    "query": RunnablePassthrough()         
})

# Final Chain Assembly
final_result = Parallel_Chain | prompt | model | parser

# 8. Fire the query through the pipeline
query_string = "Tell me basically how everyone was killed and how it was related to this video?"
answer = final_result.invoke(query_string)

print("\n--- Model Evaluation ---")
print(answer)
