# 次にすること：https://gemini.google.com/share/dea34aff1f83


import os
import shutil
from dotenv import load_dotenv

# LangChain関連のインポート
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.chains import create_history_aware_retriever

# --- 1. 環境設定 ---
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEYが環境変数に設定されていません。")

# --- 2. データベースの準備 (テスト用リセット機能付き) ---
PERSIST_DIRECTORY = "./trpg_chroma_db"
embed_model = OpenAIEmbeddings()

# テストのため、実行のたびにDBをリセットして重複を防ぐ
if os.path.exists(PERSIST_DIRECTORY):
    shutil.rmtree(PERSIST_DIRECTORY) 

# 保存する記憶データ
docs = [
    Document(page_content="レイヴンは酒場で、マスターに仕事を求めた。", metadata={"source": "セッション1"}),
    Document(page_content="マスターはレイヴンの要求を断り、冷たい目をした。", metadata={"source": "セッション1"}),
    Document(page_content="マスターはレイヴンを警戒し、交渉に応じない姿勢を見せている。", metadata={"type": "関係性"}),
    Document(page_content="ハッカーのレイヴンは、目的のためなら手段を選ばない冷徹な性格だ。", metadata={"type": "性格"}),
]

# DB作成と保存
db = Chroma.from_documents(docs, embed_model, persist_directory=PERSIST_DIRECTORY)
print("長期記憶を保存しました。")


# --- 3. RAGシステムの構築 ---

# A. 検索役 (Retriever)
retriever = db.as_retriever(search_kwargs={"k": 3})

# B. LLM (脳)
llm = ChatOpenAI(model_name="gpt-4o", temperature=0.7)

# --- クエリ変換プロンプトの定義 ---
# ユーザーの入力を、検索しやすい形（クエリ）に変換するための指示書
query_gen_system_prompt = """
あなたはTRPGセッションの「文脈分析AI」です。
ユーザー（プレイヤー）の入力と、これまでの会話履歴に基づいて、
**長期記憶（データベース）から検索すべき情報**を特定し、検索クエリを生成してください。

ユーザーの入力は以下のいずれか、または複合です：
1. **ロールプレイ（セリフ・行動）**: その行動の対象となるNPCの設定や、場所の情景描写に必要な情報を検索クエリにしてください。
   - 例: 「あいつを殴る！」 -> 検索クエリ: 「対象NPCの戦闘能力」「対象NPCの性格」
2. **GMへの質問**: 質問の答えとなる設定情報を検索クエリにしてください。
   - 例: 「ここはどんな匂いがする？」 -> 検索クエリ: 「現在の場所の環境設定」「雰囲気」
3. **メタ発言・雑談**: 物語に関係ない場合、検索クエリは生成しないでください（空文字など）。

**出力は検索クエリ（質問文やキーワード）のみを行ってください。回答は不要です。**
"""

# ★修正点: リスト形式で渡すときは from_messages を使う
query_gen_prompt = ChatPromptTemplate.from_messages([
    ("system", query_gen_system_prompt),
    # MessagesPlaceholder(variable_name="chat_history"), # 将来的な短期記憶用（今はなくてOK）
    ("human", "{input}"),
])

# --- 履歴対応（クエリ変換付き）Retrieverの作成 ---
# 入力 -> クエリ変換 -> 検索 という流れを作る
history_aware_retriever = create_history_aware_retriever(
    llm, 
    retriever, 
    query_gen_prompt
)

# C. 回答生成用の指示書 (Prompt)
prompt_template = """
あなたはTRPGのGMです。以下の【長期記憶】を元に、プレイヤーの行動に対する結果を描写してください。

【長期記憶 (Context)】
{context}

プレイヤー: {input}
GM:
"""
prompt = ChatPromptTemplate.from_template(prompt_template)


# D. 合体 (Chainの作成)

# D-1: 文書詰め込みチェーン (検索結果をプロンプトに入れる)
document_chain = create_stuff_documents_chain(llm, prompt)

# D-2: RAG実行チェーン (全体を統括)
# 普通の retriever ではなく、進化した history_aware_retriever を渡す
rag_chain = create_retrieval_chain(history_aware_retriever, document_chain)


# --- 4. 実行テスト ---
print("\n--- RAG GM 起動 ---")

# プレイヤーの入力
# 「脅す」という入力が、裏で「マスターとの関係性」などに変換されて検索されます
user_input = "俺はレイヴンだ。マスター、いい加減に情報をよこせと脅す。"
print(f"プレイヤー: {user_input}")

# チェーンの実行
response = rag_chain.invoke({"input": user_input})

# 結果の表示
print("\nGMの応答:")
print(response["answer"]) 

print("\n--- 参照した記憶 (証拠) ---")
# どのような記憶が検索されたか確認
if "context" in response and response["context"]:
    for doc in response["context"]:
        print(f"- {doc.page_content}")
else:
    print("関連する記憶は見つかりませんでした。")