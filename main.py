import os
from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import uvicorn

# ==========================================
# 1. 初始化 FastAPI 与 跨域配置
# ==========================================
app = FastAPI(
    title="AI 简历优化系统 API",
    description="基于大语言模型与 LangChain RAG 技术，提供简历一键专业化重写服务。",
    version="1.0.0"
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ==========================================
# 2. 模拟的数据库与看板数据
# ==========================================
fake_logs = [
    {"id": 1, "user": "张三", "jd": "前端开发", "tokens": 150},
    {"id": 2, "user": "李四", "jd": "算法工程师", "tokens": 230}
]

# ==========================================
# 3. 初始化大模型与 Embedding 模型 (请替换为你新生成的 Key)
# ==========================================
llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.getenv("PROJECT_api_key"),
    base_url="https://api.deepseek.com",
    streaming=True
)

embeddings = OpenAIEmbeddings(
    model="BAAI/bge-m3",
    api_key=os.getenv("PROJECT_api_key"),
    base_url="https://api.siliconflow.cn/v1",
    check_embedding_ctx_length=False  # 加上这一行
)

# ==========================================
# 4. 构建 RAG 知识库与 LangChain 链
# ==========================================
resume_snippets = [
    "负责高并发系统设计，主导重构了核心交易链路，使接口响应时间降低 40%。",
    "基于 PyTorch 搭建并微调了 7B 参数的语言模型，引入 LoRA 技术，将训练显存降低 60%。",
    "负责用户行为数据分析，构建 A/B 测试体系，使点击率提升 15%。"
]

vectorstore = FAISS.from_texts(resume_snippets, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

prompt_template = ChatPromptTemplate.from_template("""
你是一个顶级的简历优化专家。请严格参考下面的【优秀简历片段】，来优化用户的【原简历】，使其更专业、更具结果导向。

【优秀简历片段】：
{context}

【目标岗位 JD】：
{jd}

【用户原简历】：
{resume}

请直接输出优化后的简历内容，不要任何废话。
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "jd": RunnablePassthrough(), "resume": RunnablePassthrough()}
    | prompt_template
    | llm
    | StrOutputParser()
)

# ==========================================
# 5. 定义数据模型（Pydantic） - 必须在路由之前！
# ==========================================
class ResumeRequest(BaseModel):
    jd: str = Field(..., description="目标岗位的 JD 描述文本", example="招聘 AI 算法工程师，要求熟悉 PyTorch...")
    resume: str = Field(..., description="用户原简历的文本内容", example="我会写 Python，跑过一点模型...")

    model_config = {
        "json_schema_extra": {
            "example": {
                "jd": "招聘 NLP 算法工程师...",
                "resume": "我本科学历，会点 python..."
            }
        }
    }

# ==========================================
# 6. API 路由接口
# ==========================================

# 6.1 简历优化接口 (包含记录日志)
@app.post(
    "/api/optimize",
    summary="一键优化简历",
    description="接收岗位 JD 和原简历，返回流式（Streaming）输出的优化后简历文本。"
)
async def optimize_resume(req: ResumeRequest):
    # 记录日志
    fake_logs.append({
        "id": len(fake_logs) + 1,
        "user": "匿名用户",
        "jd": req.jd[:10] + "...",
        "tokens": 100
    })

    async def generate():
        async for chunk in rag_chain.astream({"jd": req.jd, "resume": req.resume}):
            yield chunk

    return StreamingResponse(generate(), media_type="text/plain")
# 模拟的用户数据库
users_db = [
    {"id": 1, "username": "zhangsan", "role": "普通用户", "status": "正常"},
    {"id": 2, "username": "lisi", "role": "VIP 用户", "status": "正常"},
    {"id": 3, "username": "wangwu", "role": "普通用户", "status": "已封禁"}
]

# 获取用户列表
@app.get("/api/admin/users")
async def get_users():
    return users_db

# 切换用户状态（封禁/解封）
@app.post("/api/admin/users/{user_id}/toggle")
async def toggle_user_status(user_id: int):
    for user in users_db:
        if user["id"] == user_id:
            user["status"] = "已封禁" if user["status"] == "正常" else "正常"
            return {"message": f"用户状态已切换为: {user['status']}"}
    return {"error": "用户不存在"}

# 6.2 获取后台看板数据
@app.get("/api/admin/dashboard")
async def get_dashboard():
    total_tokens = sum(log["tokens"] for log in fake_logs)
    return {"total_users": 120, "total_requests": len(fake_logs), "total_tokens": total_tokens}

@app.get("/")
def home():
    return {"msg": "后端已成功运行！"}
# 6.3 获取调用日志表格
@app.get("/api/admin/logs")
async def get_logs():
    return fake_logs

# ==========================================
# 7. 启动服务 (只保留这一个启动入口)
# ==========================================
# 增加一个登录请求的数据模型
class LoginRequest(BaseModel):
    username: str
    password: str

# 模拟的数据库中的管理员账号
ADMIN_USER = "a"
ADMIN_PASS = "1"

@app.post("/api/login", summary="管理员登录")
async def login(req: LoginRequest):
    # 验证账号密码
    if req.username == ADMIN_USER and req.password == ADMIN_PASS:
        # 真实项目中这里会生成 JWT Token，为了演示，我们发一个假 Token
        return {"code": 200, "message": "登录成功", "token": "mock-token-abc-123"}
    else:
        # 抛出 401 异常
        from fastapi import HTTPException
        raise HTTPException(status_code=401, detail="用户名或密码错误")

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)