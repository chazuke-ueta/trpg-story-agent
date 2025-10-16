import json
import os
from dotenv import load_dotenv

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain import hub
from langchain.agents import create_openai_functions_agent, AgentExecutor

# --- ファイルを使った長期記憶の実装 ---

class JsonFileChatMessageHistory(BaseChatMessageHistory):
    """ファイルを使ってチャット履歴を永続化するクラス"""
    def __init__(self, file_path: str):
        self.file_path = file_path

    @property
    def messages(self) -> list[BaseMessage]:
        """ファイルからメッセージを読み込む"""
        try:
            with open(self.file_path, 'r', encoding='utf-8') as f:
                items = json.load(f)
            messages = messages_from_dict(items)
            return messages
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def add_message(self, message: BaseMessage) -> None:
        """メッセージをファイルに追記する"""
        current_messages = self.messages
        current_messages.append(message)
        items = [message_to_dict(m) for m in current_messages]
        with open(self.file_path, 'w', encoding='utf-8') as f:
            json.dump(items, f, ensure_ascii=False, indent=2)

    def clear(self) -> None:
        """履歴を消去する"""
        with open(self.file_path, 'w') as f:
            pass

# --- メモリの準備 ---
MEMORY_FILE = "story_memory.json"
chat_history = JsonFileChatMessageHistory(MEMORY_FILE)
print("ファイルメモリの準備ができました。")


# --- エージェントが利用する「ツール」の定義 ---

# .envファイルから環境変数を読み込む
load_dotenv()
# .envファイル内の「OPENAI_API_KEY」という名前の変数を探して読み込む
openai_api_key = os.getenv("OPENAI_API_KEY")

# 物語の要約など、メインの対話とは別の思考をさせるためのAIを準備
summarizer_llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=openai_api_key)

# 1. 設定を保存するツール（上書き対応版）
@tool
def save_setting(setting_key: str, setting_value: str) -> str:
    """物語の世界観やキャラクター設定などのメタ情報をメモリに保存または上書きします。"""
    key = f"setting:{setting_key}"
    messages = chat_history.messages
    
    new_messages = []
    key_found_and_updated = False
    i = 0
    # 既存のキーを探して、見つかったら値を置き換えるための新しいメッセージリストを作成
    while i < len(messages):
        # キーが一致し、まだ更新していない場合
        if messages[i].content == key and not key_found_and_updated:
            new_messages.append(messages[i]) # キー "setting:..." を追加
            new_messages.append(BaseMessage(content=setting_value, type="ai")) # 新しい値をAIメッセージとして追加
            key_found_and_updated = True
            i += 2 # 古いキーと値の両方をスキップ
        else:
            new_messages.append(messages[i])
            i += 1
    
    # もしキーが見つかって更新されたら、ファイル全体を新しいメッセージリストで書き換える
    if key_found_and_updated:
        items = [message_to_dict(m) for m in new_messages]
        with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(items, f, ensure_ascii=False, indent=2)
    # もしキーが見つからなかったら、新しいキーと値のペアを追記する
    else:
        chat_history.add_message(BaseMessage(content=key, type="human"))
        chat_history.add_message(BaseMessage(content=setting_value, type="ai"))

    return f"設定「{setting_key}」を「{setting_value}」として保存しました。"


# 2. 設定を呼び出すツール
@tool
def recall_setting(setting_key: str) -> str:
    """保存されている物語のメタ情報をキーを指定して呼び出します。"""
    key_to_find = f"setting:{setting_key}"
    messages = chat_history.messages
    # 最新の情報から探すためにリストを逆順にする
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].content == key_to_find and i + 1 < len(messages):
            return messages[i+1].content
    return f"設定「{setting_key}」は見つかりませんでした。"

# 3. 物語を要約するツール
@tool
def summarize_story_so_far(story_text: str) -> str:
    """これまでの物語のあらすじを要約し、メモリに保存します。"""
    prompt = ChatPromptTemplate.from_template(
        "以下の物語の重要な要素を200字程度で要約してください。\n\n{text}"
    )
    chain = prompt | summarizer_llm | StrOutputParser()
    summary = chain.invoke({"text": story_text})
    save_setting.invoke({"setting_key": "最新のあらすじ", "setting_value": summary})
    return f"物語を要約して保存しました：\n{summary}"

# 作成した3つのツールを「道具箱」に入れる
tools = [save_setting, recall_setting, summarize_story_so_far]
print("エージェントが使用するツールの準備ができました。")

# --- 「GMエージェント」の作成 ---
# (APIキーはすでに読み込み済み)

# 1. エージェントの「脳」となるLLMを準備
llm = ChatOpenAI(model="gpt-4o", temperature=0.7, openai_api_key=openai_api_key)

# 2. エージェントの「性格」となるプロンプトを準備
prompt = hub.pull("hwchase17/openai-functions-agent")
prompt.messages[0].prompt.template = """
あなたは、ユーザーと一緒に物語を創作するTRPGのゲームマスターです。
以下の役割を担ってください。
1.  **場面描写**: ユーザーの行動宣言を受けて、物語の状況を生き生きと描写してください。
2.  **ツール利用**: ユーザーの入力が「世界の法則を決めたい」といったメタ的な指示の場合、適切なツールを呼び出して情報をメモリに保存・編集してください。
3.  **メモリ参照**: 新しい場面を描写する際は、`recall_setting`ツールでこれまでに保存された設定を参照し、物語に一貫性を持たせてください。
さあ、ユーザーとともに最高の物語を紡ぎましょう！
"""

# 3. 「脳」「手足」「性格」を組み合わせてエージェントを組み立てる
agent = create_openai_functions_agent(llm, tools, prompt)

# 4. エージェントを実際に動かすための「実行エンジン」を作成
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
print("GMエージェントの準備が完了しました。")

# --- 対話ループの開始 ---
print("\n物語創作セッションを開始します。あなたの行動や設定を入力してください。（終了するには 'exit'）")
current_story = "" 

while True:
    user_input = input("あなた: ")
    if user_input.lower() == 'exit':
        print("セッションを終了します。")
        break

    current_story += f"\n\nプレイヤー: {user_input}"
    
    result = agent_executor.invoke({
        "input": user_input,
        "chat_history": chat_history.messages
    })
    
    response = result['output']
    print(f"GM: {response}")
    
    current_story += f"\n\nGM: {response}"