import os
from dotenv import load_dotenv # 環境変数(.envファイル)を読み込む
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain.chains import ConversationChain
from langchain.memory import ConversationSummaryBufferMemory

# --- 認証情報の設定と環境変数の読み込み ---
load_dotenv() # .envファイルから環境変数を読み込む（OPENAI_API_KEYを設定）

# 環境変数が読み込まれたか確認
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEYが環境変数に設定されていません。")

# 1. LLM（脳みそ）の準備
llm = ChatOpenAI(model_name="gpt-4o", temperature=0.7)

# 2. 記憶装置の準備：ConversationSummaryBufferMemory
# トークン節約のため、max_token_limitを50に設定
memory = ConversationSummaryBufferMemory(
    llm=llm,
    max_token_limit=50, 
    return_messages=True
)

# 3. Prompt（指示書）の準備
template = """
あなたはファンタジーTRPGの熟練ゲームマスターです。荒廃したサイバーパンクの世界観で物語を進めてください。

【これまでの物語（自動要約）】
{history}

プレイヤー: {input}
GM:"""

prompt = PromptTemplate(
    input_variables=["history", "input"],
    template=template
)

# 4. Chain（合体）
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    prompt=prompt,
    verbose=True # 裏側で何が起きているか（プロンプトの内容など）を表示
)

# --- 対話ループの開始 ---
print("--- TRPGセッション開始 (賢い短期記憶テスト) ---")

while True:
    try:
        user_input = input("あなた: ")
        if user_input.lower() == 'exit':
            break
        
        # AIに投げかけて、返事をもらう
        response = conversation.predict(input=user_input)
        
        # GMの応答を確実に表示
        print(f"\nGM: {response}\n") 
        
    except Exception as e:
        print(f"\n[エラー]: 処理中に問題が発生しました。{e}\n")
        break