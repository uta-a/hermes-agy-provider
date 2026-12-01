# hermes-agy-provider

Hermes Agent で Google Antigravity (`agy`) を **常駐 ACP サブプロセス (`agy acp --stdio`)** として動かし、**Gemini 4 Neon** および **Gemini 4 Hydrogen** を Hermes のメインモデルとして運用するための `model-provider` プラグインです。

## 主な特徴

- **常駐 ACP サブプロセス**: `agy acp --stdio --include-default-customizations=false` を1回起動してプロセス内に常駐させ、ターンごとのプロセス起動・初期化オーバーヘッドを削減します。
- **マルチセッション多重化 & プロンプトキャッシュ最適化**: 1つの常駐 `agy acp` プロセス上で JSON-RPC 2.0 ID と `sessionId` により複数リクエストを同時処理できます。同じ会話の続きでは ACP `sessionId` を再利用して差分メッセージのみ送信することでバックエンドのプロンプトキャッシュ（約 85%+）を効かせ、巻き戻し・圧縮・新規会話時は自動で新しいセッションへ切り替えます。子プロセス異常終了時は自動再起動します。
- **モデルとエフォートの完全分離**:
  - モデルはモデル名のみ指定: `gemini-4-neon` (エイリアス `neon`), `gemini-4-hydrogen` (エイリアス `hydrogen`)
  - 思考エフォート (`thought_level`) は Hermes 側の `agent.reasoning_effort` や `/reasoning <low|medium|high|xhigh>` で個別に設定（ACP `session/set_config_option` で `model` と `thought_level` を独立送信）
- **Hermes ツールブリッジ & 安全性**: AGY 自身の組み込みツール権限要求 (`session/request_permission`) は自動拒否し、Hermes のツール呼び出しは `<tool_call>` ブリッジ経由で安全に Hermes 側が実行します。
- **リアルタイムストリーミング & Vision & Usage 対応**:
  - ツール定義なしの応答は `agent_message_chunk` / `agent_thought_chunk` を逐次ストリーム出力
  - `image_url` (base64 data URI) を ACP `image` ブロックへ変換
  - ACP `usage` (`inputTokens`, `outputTokens`, `cachedReadTokens`, `thoughtTokens`) を OpenAI 互換の `usage` に反映

## インストール

### 方法 1: `hermes plugins install` で GitHub から導入（一番簡単）

```bash
hermes plugins install uta-a/hermes-agy-provider --enable
```

### 方法 2: ローカルクローンから `$HERMES_HOME/plugins/model-providers/` にリンク

Windows (PowerShell):

```powershell
.\install.ps1
```

コピーで配置する場合:

```powershell
.\install.ps1 -Copy
```

### 方法 3: pip (editable) インストール

```bash
pip install -e .
```

(`plugins.enabled` に `agy-acp` を追加して有効化します)

## Hermes のメインモデルに設定する

`$HERMES_HOME/config.yaml`（通常 `C:\Users\<user>\AppData\Local\hermes\config.yaml` または `~/.hermes/config.yaml`）の `model` セクションを以下のように設定します:

```yaml
model:
  provider: agy-acp
  default: gemini-4-neon   # または gemini-4-hydrogen (エイリアス: neon / hydrogen)

agent:
  reasoning_effort: medium # low | medium | high | xhigh
```

チャット中の切り替え例:

- モデル切り替え: `/model neon` / `/model hydrogen` / `/model gemini-4-neon` / `/model gemini-4-hydrogen`
- エフォート切り替え: `/reasoning low` / `/reasoning medium` / `/reasoning high` / `/reasoning xhigh`

## 環境変数（オプション）

| 環境変数 | 既定値 | 説明 |
| --- | --- | --- |
| `HERMES_AGY_ACP_COMMAND` / `AGY_CLI_PATH` | `agy` | 起動する `agy` 実行ファイルのパス |
| `HERMES_AGY_ACP_ARGS` | `acp --stdio --include-default-customizations=false` | `agy` に渡す引数（`shlex.split` で分割） |
| `HERMES_AGY_THOUGHT_LEVEL` | (未設定) | Hermes から `reasoning_effort` が渡されない場合のデフォルト `thought_level` (`low`/`medium`/`high`/`xhigh`) |
| `HERMES_AGY_REUSE_SESSION` | `1` | `1` で同一会話の ACP セッションを再利用（キャッシュ有効）、`0` でターンごとに新規セッション |
| `HERMES_AGY_ONLY_NEON_HYDROGEN` | `false` | `1` / `true` にするとモデル一覧を Neon / Hydrogen のみに絞る |

## テスト

```powershell
python -m unittest discover -s tests -v
```
