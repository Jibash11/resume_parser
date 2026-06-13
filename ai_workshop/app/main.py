from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router as api_router
from app.core.embedder import VectorStoreManager
from app.core.llm import is_real_key
from app.config import settings

app = FastAPI(
    title="AI Resume Parser & Candidate Matcher",
    description="Production-ready RAG system leveraging LangChain, ChromaDB, and FastAPI.",
    version="1.0.0"
)

# Configure CORS for flexible frontend integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Router
app.include_router(api_router)

@app.get("/", response_class=HTMLResponse)
async def index_dashboard():
    """Returns a premium, fully interactive HTML status and parsing dashboard for the service."""
    openai_configured = is_real_key(settings.OPENAI_API_KEY)
    gemini_configured = is_real_key(settings.GOOGLE_API_KEY)
    
    openai_badge = '<span class="status-badge status-active">Active</span>' if openai_configured else '<span class="status-badge status-mock">Mock Fallback</span>'
    gemini_badge = '<span class="status-badge status-active">Active</span>' if gemini_configured else '<span class="status-badge status-mock">Mock Fallback</span>'

    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>AI Resume Screener & Matcher Dashboard</title>
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Inter:wght@300;400;500;600&display=swap" rel="stylesheet">
        <style>
            :root {{
                --bg-gradient: linear-gradient(135deg, #090d16 0%, #050515 100%);
                --glass-bg: rgba(17, 24, 39, 0.75);
                --glass-border: rgba(255, 255, 255, 0.08);
                --text-primary: #f8fafc;
                --text-secondary: #94a3b8;
                --text-muted: #64748b;
                --accent-cyan: #06b6d4;
                --accent-purple: #8b5cf6;
                --success: #10b981;
                --warning: #f59e0b;
                --danger: #ef4444;
            }}
            
            * {{
                box-sizing: border-box;
                margin: 0;
                padding: 0;
            }}
            
            body {{
                font-family: 'Inter', sans-serif;
                background: var(--bg-gradient);
                color: var(--text-primary);
                min-height: 100vh;
                display: flex;
                flex-direction: column;
                overflow-x: hidden;
            }}
            
            h1, h2, h3, h4 {{
                font-family: 'Outfit', sans-serif;
                font-weight: 700;
            }}

            /* --- TOP HEADER --- */
            header {{
                background: rgba(15, 23, 42, 0.4);
                backdrop-filter: blur(12px);
                border-bottom: 1px solid var(--glass-border);
                padding: 1.25rem 2rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                position: sticky;
                top: 0;
                z-index: 100;
            }}

            .logo-section h1 {{
                font-size: 1.6rem;
                background: linear-gradient(to right, var(--accent-cyan), var(--accent-purple));
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                letter-spacing: -0.02em;
            }}

            .logo-section p {{
                font-size: 0.8rem;
                color: var(--text-secondary);
            }}

            .header-status {{
                display: flex;
                gap: 1rem;
                align-items: center;
            }}

            .provider-status {{
                font-size: 0.85rem;
                display: flex;
                align-items: center;
                gap: 0.5rem;
                background: rgba(255, 255, 255, 0.03);
                padding: 0.35rem 0.75rem;
                border-radius: 8px;
                border: 1px solid var(--glass-border);
            }}

            .status-badge {{
                font-size: 0.7rem;
                font-weight: 600;
                padding: 0.15rem 0.4rem;
                border-radius: 4px;
                text-transform: uppercase;
            }}

            .status-active {{
                background: rgba(16, 185, 129, 0.15);
                color: var(--success);
                border: 1px solid rgba(16, 185, 129, 0.3);
            }}

            .status-mock {{
                background: rgba(245, 158, 11, 0.15);
                color: var(--warning);
                border: 1px solid rgba(245, 158, 11, 0.3);
            }}

            /* --- MAIN GRID --- */
            .main-content {{
                flex: 1;
                display: grid;
                grid-template-columns: 320px 1fr;
                min-height: calc(100vh - 75px);
            }}

            /* --- SIDEBAR --- */
            aside {{
                background: rgba(10, 15, 30, 0.4);
                border-right: 1px solid var(--glass-border);
                padding: 1.5rem;
                display: flex;
                flex-direction: column;
                gap: 1.5rem;
                overflow-y: auto;
            }}

            .section-title {{
                font-size: 0.9rem;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                color: var(--text-secondary);
                margin-bottom: 0.75rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
            }}

            /* Uploader Drag Zone */
            .upload-zone {{
                background: rgba(255, 255, 255, 0.02);
                border: 2px dashed rgba(255, 255, 255, 0.12);
                border-radius: 12px;
                padding: 1.5rem 1rem;
                text-align: center;
                cursor: pointer;
                transition: all 0.3s ease;
                position: relative;
            }}

            .upload-zone:hover {{
                border-color: var(--accent-cyan);
                background: rgba(6, 182, 212, 0.02);
            }}

            .upload-zone input[type="file"] {{
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                opacity: 0;
                cursor: pointer;
            }}

            .upload-icon {{
                font-size: 2rem;
                color: var(--text-secondary);
                margin-bottom: 0.5rem;
            }}

            .upload-text {{
                font-size: 0.85rem;
                color: var(--text-secondary);
            }}

            .upload-text span {{
                color: var(--accent-cyan);
                font-weight: 500;
            }}

            /* Candidates List */
            .candidates-list-container {{
                flex: 1;
                display: flex;
                flex-direction: column;
            }}

            .candidates-list {{
                list-style: none;
                display: flex;
                flex-direction: column;
                gap: 0.75rem;
                overflow-y: auto;
                max-height: 400px;
            }}

            .candidate-card {{
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid var(--glass-border);
                border-radius: 10px;
                padding: 0.75rem;
                transition: all 0.2s ease;
            }}

            .candidate-card:hover {{
                border-color: rgba(255, 255, 255, 0.2);
                background: rgba(255, 255, 255, 0.05);
            }}

            .cand-header {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 0.25rem;
            }}

            .cand-name {{
                font-weight: 600;
                font-size: 0.9rem;
                color: var(--text-primary);
            }}

            .cand-email {{
                font-size: 0.75rem;
                color: var(--text-secondary);
                margin-bottom: 0.5rem;
                word-break: break-all;
            }}

            .cand-skills {{
                display: flex;
                flex-wrap: wrap;
                gap: 0.25rem;
            }}

            .skill-pill {{
                font-size: 0.7rem;
                background: rgba(139, 92, 246, 0.15);
                color: #c084fc;
                padding: 0.1rem 0.4rem;
                border-radius: 4px;
                border: 1px solid rgba(139, 92, 246, 0.2);
            }}

            .no-candidates {{
                text-align: center;
                padding: 2rem 0;
                font-size: 0.85rem;
                color: var(--text-muted);
                border: 1px dashed var(--glass-border);
                border-radius: 12px;
            }}

            /* --- DASHBOARD VIEW --- */
            main {{
                padding: 2rem;
                display: flex;
                flex-direction: column;
                gap: 2rem;
                overflow-y: auto;
                max-height: calc(100vh - 75px);
            }}

            .dashboard-grid {{
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 2rem;
            }}

            .card {{
                background: var(--glass-bg);
                backdrop-filter: blur(12px);
                border: 1px solid var(--glass-border);
                border-radius: 18px;
                padding: 1.75rem;
                display: flex;
                flex-direction: column;
                gap: 1.25rem;
                position: relative;
            }}

            .card-title {{
                font-size: 1.2rem;
                color: var(--text-primary);
                display: flex;
                justify-content: space-between;
                align-items: center;
            }}

            textarea {{
                width: 100%;
                height: 250px;
                background: rgba(15, 23, 42, 0.6);
                border: 1px solid var(--glass-border);
                border-radius: 12px;
                padding: 1rem;
                color: var(--text-primary);
                font-family: inherit;
                font-size: 0.9rem;
                resize: none;
                outline: none;
                transition: border-color 0.2s ease;
            }}

            textarea:focus {{
                border-color: var(--accent-cyan);
            }}

            .btn {{
                display: inline-flex;
                align-items: center;
                justify-content: center;
                padding: 0.75rem 1.75rem;
                font-size: 0.95rem;
                font-weight: 600;
                border-radius: 10px;
                border: none;
                cursor: pointer;
                transition: all 0.2s ease;
            }}

            .btn-primary {{
                background: linear-gradient(to right, var(--accent-cyan), var(--accent-purple));
                color: white;
                box-shadow: 0 4px 15px rgba(139, 92, 246, 0.2);
            }}

            .btn-primary:hover {{
                transform: translateY(-1px);
                box-shadow: 0 6px 20px rgba(139, 92, 246, 0.4);
            }}

            .btn-secondary {{
                background: rgba(255, 255, 255, 0.05);
                color: var(--text-primary);
                border: 1px solid var(--glass-border);
            }}

            .btn-secondary:hover {{
                background: rgba(255, 255, 255, 0.1);
            }}
            
            .btn-danger {{
                background: rgba(239, 68, 68, 0.1);
                color: var(--danger);
                border: 1px solid rgba(239, 68, 68, 0.3);
            }}
            
            .btn-danger:hover {{
                background: rgba(239, 68, 68, 0.2);
            }}

            .btn:disabled {{
                opacity: 0.5;
                cursor: not-allowed;
                transform: none !important;
                box-shadow: none !important;
            }}

            /* Matching Options Form */
            .options-row {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                gap: 1rem;
            }}

            .provider-select {{
                background: rgba(15, 23, 42, 0.8);
                border: 1px solid var(--glass-border);
                border-radius: 8px;
                padding: 0.5rem 1rem;
                color: var(--text-primary);
                outline: none;
            }}

            /* --- MATCH RESULTS LIST --- */
            .results-container {{
                display: flex;
                flex-direction: column;
                gap: 1rem;
            }}

            .result-card {{
                background: rgba(255, 255, 255, 0.02);
                border: 1px solid var(--glass-border);
                border-radius: 12px;
                padding: 1.25rem;
                transition: all 0.3s ease;
            }}

            .result-card:hover {{
                border-color: rgba(255, 255, 255, 0.12);
            }}

            .result-header {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 1rem;
                cursor: pointer;
            }}

            .result-title-section h4 {{
                font-size: 1.1rem;
                color: var(--text-primary);
            }}

            .result-title-section p {{
                font-size: 0.8rem;
                color: var(--text-secondary);
            }}

            /* Circular Progress Circle */
            .score-circle-container {{
                display: flex;
                align-items: center;
                gap: 1.25rem;
            }}

            .score-badge-pills {{
                display: flex;
                gap: 0.5rem;
            }}

            .score-pill {{
                font-size: 0.75rem;
                padding: 0.2rem 0.5rem;
                border-radius: 6px;
                font-weight: 500;
                background: rgba(255, 255, 255, 0.04);
                border: 1px solid var(--glass-border);
            }}

            .score-pill span {{
                font-weight: 700;
                color: var(--accent-cyan);
            }}

            .score-circle {{
                width: 60px;
                height: 60px;
                border-radius: 50%;
                background: conic-gradient(var(--accent-cyan) var(--percentage), rgba(255, 255, 255, 0.1) 0);
                display: flex;
                align-items: center;
                justify-content: center;
                position: relative;
            }}

            .score-circle::after {{
                content: attr(data-score);
                position: absolute;
                width: 48px;
                height: 48px;
                border-radius: 50%;
                background: #0d1222;
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: 700;
                font-size: 0.95rem;
                color: var(--text-primary);
            }}

            /* Collapsible details */
            .result-details {{
                border-top: 1px solid var(--glass-border);
                padding-top: 1rem;
                margin-top: 0.5rem;
                display: flex;
                flex-direction: column;
                gap: 1rem;
            }}

            .justification {{
                font-size: 0.85rem;
                line-height: 1.5;
                color: var(--text-secondary);
            }}

            .pro-con-grid {{
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 1rem;
            }}

            .pro-con-card {{
                padding: 0.85rem;
                border-radius: 8px;
                font-size: 0.8rem;
            }}

            .strengths-card {{
                background: rgba(16, 185, 129, 0.05);
                border: 1px solid rgba(16, 185, 129, 0.15);
                color: #a7f3d0;
            }}

            .gaps-card {{
                background: rgba(239, 68, 68, 0.05);
                border: 1px solid rgba(239, 68, 68, 0.15);
                color: #fca5a5;
            }}

            .pro-con-list {{
                margin-top: 0.5rem;
                list-style: none;
                display: flex;
                flex-direction: column;
                gap: 0.35rem;
            }}

            .pro-con-list li {{
                display: flex;
                gap: 0.5rem;
            }}

            .pro-con-list li::before {{
                content: '•';
                font-weight: bold;
            }}

            .strengths-card li::before {{
                color: var(--success);
            }}

            .gaps-card li::before {{
                color: var(--danger);
            }}

            /* --- CHAT BOT SECTION --- */
            .chat-container {{
                flex: 1;
                display: flex;
                flex-direction: column;
                height: 100%;
                min-height: 400px;
                max-height: 480px;
            }}

            .chat-messages {{
                flex: 1;
                overflow-y: auto;
                display: flex;
                flex-direction: column;
                gap: 1rem;
                padding: 1rem;
                background: rgba(15, 23, 42, 0.4);
                border-radius: 12px;
                border: 1px solid var(--glass-border);
                margin-bottom: 1rem;
            }}

            .chat-bubble {{
                max-width: 85%;
                padding: 0.75rem 1rem;
                border-radius: 14px;
                font-size: 0.85rem;
                line-height: 1.5;
            }}

            .bubble-user {{
                align-self: flex-end;
                background: var(--accent-purple);
                color: white;
                border-bottom-right-radius: 2px;
            }}

            .bubble-ai {{
                align-self: flex-start;
                background: rgba(255, 255, 255, 0.05);
                border: 1px solid var(--glass-border);
                color: var(--text-primary);
                border-bottom-left-radius: 2px;
            }}

            .chat-input-row {{
                display: flex;
                gap: 0.75rem;
            }}

            .chat-input {{
                flex: 1;
                background: rgba(15, 23, 42, 0.8);
                border: 1px solid var(--glass-border);
                border-radius: 10px;
                padding: 0.75rem 1rem;
                color: var(--text-primary);
                outline: none;
                font-size: 0.9rem;
            }}

            .chat-input:focus {{
                border-color: var(--accent-cyan);
            }}

            .source-tag {{
                display: inline-block;
                font-size: 0.7rem;
                font-weight: 500;
                background: rgba(6, 182, 212, 0.15);
                color: #22d3ee;
                border: 1px solid rgba(6, 182, 212, 0.2);
                border-radius: 4px;
                padding: 0.05rem 0.3rem;
                margin-top: 0.5rem;
                margin-right: 0.25rem;
            }}

            /* --- LOADING SPINNER --- */
            .loader-overlay {{
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background: rgba(15, 23, 42, 0.85);
                backdrop-filter: blur(4px);
                z-index: 10;
                display: none;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                border-radius: 18px;
                gap: 1rem;
            }}

            .spinner {{
                width: 50px;
                height: 50px;
                border: 4px solid rgba(255, 255, 255, 0.1);
                border-top-color: var(--accent-cyan);
                border-radius: 50%;
                animation: spin 1s infinite linear;
            }}

            @keyframes spin {{
                0% {{ transform: rotate(0deg); }}
                100% {{ transform: rotate(360deg); }}
            }}

            .loader-text {{
                font-size: 0.95rem;
                color: var(--text-secondary);
                font-weight: 500;
            }}
        </style>
    </head>
    <body>
        <!-- HEADER -->
        <header>
            <div class="logo-section">
                <h1>AI Resume Parser & Matcher</h1>
                <p>Enterprise Recruitment RAG Screening Pipeline</p>
            </div>
            
            <div class="header-status">
                <a href="/docs" class="btn btn-secondary" style="padding: 0.4rem 1rem; font-size: 0.8rem; text-decoration: none; display: inline-flex; align-items: center;">Swagger API Docs</a>
                <a href="/api/health" class="btn btn-secondary" style="padding: 0.4rem 1rem; font-size: 0.8rem; text-decoration: none; display: inline-flex; align-items: center;">System Health JSON</a>
                <div class="provider-status">
                    <span>OpenAI:</span>
                    {openai_badge}
                </div>
                <div class="provider-status">
                    <span>Gemini:</span>
                    {gemini_badge}
                </div>
                <button class="btn btn-danger" onclick="clearDatabase()" style="padding: 0.4rem 1rem; font-size: 0.8rem;">Clear DB</button>
            </div>
        </header>

        <!-- MAIN LAYOUT -->
        <div class="main-content">
            <!-- SIDEBAR -->
            <aside>
                <div>
                    <h3 class="section-title">Upload Resumes</h3>
                    <div class="upload-zone">
                        <div class="upload-icon">📂</div>
                        <div class="upload-text">
                            Drag & Drop PDF Resumes here or <br>
                            <span>browse files</span>
                        </div>
                        <input type="file" id="resumeUploader" multiple accept=".pdf" onchange="uploadFiles(event)">
                    </div>
                </div>

                <div class="candidates-list-container">
                    <h3 class="section-title">
                        Parsed Candidates 
                        <span id="candidateCount" style="color: var(--accent-cyan); font-weight: bold;">(0)</span>
                    </h3>
                    <ul class="candidates-list" id="candidatesList">
                        <!-- Parsed Candidates injected here -->
                    </ul>
                </div>
            </aside>

            <!-- MAIN SCREEN -->
            <main>
                <div class="dashboard-grid">
                    <!-- JOB DESCRIPTION INPUT CARD -->
                    <div class="card" id="jdCard">
                        <div class="loader-overlay" id="matchLoader">
                            <div class="spinner"></div>
                            <div class="loader-text">Analyzing & Matching Candidates...</div>
                        </div>
                        
                        <h3 class="card-title">Job Description Screen</h3>
                        <textarea id="jobDescriptionText" placeholder="Paste the Job Description (JD) here to evaluate the uploaded candidates..."></textarea>
                        
                        <div class="options-row">
                            <div>
                                <label for="providerSelect" style="font-size: 0.85rem; color: var(--text-secondary); margin-right: 0.5rem;">LLM Provider:</label>
                                <select id="providerSelect" class="provider-select">
                                    <option value="">Config Default</option>
                                    <option value="openai">OpenAI</option>
                                    <option value="gemini">Google Gemini</option>
                                </select>
                            </div>
                            <button class="btn btn-primary" onclick="runMatch()">Evaluate & Match</button>
                        </div>
                    </div>

                    <!-- AI CANDIDATE Q&A CARD -->
                    <div class="card">
                        <div class="loader-overlay" id="chatLoader">
                            <div class="spinner"></div>
                            <div class="loader-text">AI is querying candidate pool...</div>
                        </div>

                        <h3 class="card-title">Candidate QA Chat (RAG)</h3>
                        <div class="chat-container">
                            <div class="chat-messages" id="chatMessages">
                                <div class="chat-bubble bubble-ai">
                                    Hi! Ask me anything about your uploaded candidates (e.g. "Who has AWS experience?", "What degrees do they hold?").
                                </div>
                            </div>
                            <div class="chat-input-row">
                                <input type="text" id="chatInput" class="chat-input" placeholder="Ask a question..." onkeydown="handleChatKey(event)">
                                <button class="btn btn-primary" onclick="sendChat()" style="padding: 0.5rem 1.25rem;">Ask AI</button>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- MATCH RESULTS DASHBOARD -->
                <div class="card" style="flex: 1;" id="resultsCard">
                    <h3 class="card-title">Evaluation Results</h3>
                    <div id="resultsHeadline" style="color: var(--text-secondary); font-size: 0.9rem;">
                        Upload resumes and click "Evaluate & Match" to rank candidates.
                    </div>
                    <div class="results-container" id="resultsContainer">
                        <!-- Ranked matching profiles output here -->
                    </div>
                </div>
            </main>
        </div>

        <script>
            // Initial candidates load
            window.addEventListener('DOMContentLoaded', loadCandidates);

            async function loadCandidates() {{
                try {{
                    const res = await fetch('/api/candidates');
                    if (res.ok) {{
                        const data = await res.json();
                        renderCandidates(data.candidates);
                    }}
                }} catch (err) {{
                    console.error("Failed to load candidates", err);
                }}
            }}

            function renderCandidates(candidates) {{
                const list = document.getElementById('candidatesList');
                const countBadge = document.getElementById('candidateCount');
                list.innerHTML = '';
                countBadge.textContent = `(${{candidates.length}})`;

                if (candidates.length === 0) {{
                    list.innerHTML = `<li class="no-candidates">No candidate resumes parsed yet.</li>`;
                    return;
                }}

                candidates.forEach(c => {{
                    const li = document.createElement('li');
                    li.className = 'candidate-card';
                    
                    const skillsPills = c.technical_skills.slice(0, 4)
                        .map(s => `<span class="skill-pill">${{s}}</span>`)
                        .join(' ');

                    li.innerHTML = `
                        <div class="cand-header">
                            <span class="cand-name">${{c.candidate_name}}</span>
                        </div>
                        <div class="cand-email">${{c.email || 'No email found'}}</div>
                        <div class="cand-skills">
                            ${{skillsPills}}
                            ${{c.technical_skills.length > 4 ? '<span class="skill-pill">+' + (c.technical_skills.length - 4) + '</span>' : ''}}
                        </div>
                    `;
                    list.appendChild(li);
                }});
            }}

            async function uploadFiles(event) {{
                const files = event.target.files;
                if (!files || files.length === 0) return;

                const formData = new FormData();
                for (let i = 0; i < files.length; i++) {{
                    formData.append('files', files[i]);
                }}

                const provider = document.getElementById('providerSelect').value;
                const headers = {{}};
                if (provider) {{
                    headers['X-Provider'] = provider;
                }}

                // Set loader state
                const list = document.getElementById('candidatesList');
                list.innerHTML = `<li class="no-candidates" style="border-color: var(--accent-cyan); color: var(--accent-cyan);">Parsing Uploaded Files...</li>`;

                try {{
                    const res = await fetch('/api/resumes/upload', {{
                        method: 'POST',
                        headers: headers,
                        body: formData
                    }});

                    if (res.ok) {{
                        const data = await res.json();
                        alert(`Successfully parsed ${{data.candidates.length}} candidate(s).`);
                    }} else {{
                        const errData = await res.json();
                        alert(`Error parsing file: ${{errData.detail || 'Unknown error'}}`);
                    }}
                }} catch (err) {{
                    alert(`Failed to connect to parser: ${{err.message}}`);
                }} finally {{
                    loadCandidates();
                    // Reset input
                    event.target.value = '';
                }}
            }}

            async function runMatch() {{
                const jd = document.getElementById('jobDescriptionText').value.trim();
                if (!jd) {{
                    alert("Please enter a Job Description to match against.");
                    return;
                }}

                const provider = document.getElementById('providerSelect').value;
                const payload = {{
                    job_description: jd
                }};
                if (provider) payload.provider = provider;

                const loader = document.getElementById('matchLoader');
                loader.style.display = 'flex';

                try {{
                    const res = await fetch('/api/match', {{
                        method: 'POST',
                        headers: {{ 'Content-Type': 'application/json' }},
                        body: JSON.stringify(payload)
                    }});

                    if (res.ok) {{
                        const data = await res.json();
                        renderMatchResults(data);
                    }} else {{
                        const errData = await res.json();
                        alert(`Matching failed: ${{errData.detail || 'Unknown error'}}`);
                    }}
                }} catch (err) {{
                    alert(`Connection error: ${{err.message}}`);
                }} finally {{
                    loader.style.display = 'none';
                }}
            }}

            function renderMatchResults(data) {{
                const headline = document.getElementById('resultsHeadline');
                const container = document.getElementById('resultsContainer');
                
                headline.innerHTML = `Job Role Target Requirements Summary: <strong style="color: var(--accent-cyan);">${{data.job_description_summary}}</strong>`;
                container.innerHTML = '';

                if (data.match_results.length === 0) {{
                    container.innerHTML = `<div class="no-candidates">No candidates registered in database. Please upload resumes first.</div>`;
                    return;
                }}

                data.match_results.forEach((r, idx) => {{
                    const card = document.createElement('div');
                    card.className = 'result-card';
                    
                    const score = Math.round(r.overall_score);
                    
                    const strengthsList = r.strengths.map(s => `<li>${{s}}</li>`).join('');
                    const gapsList = r.gaps.map(g => `<li>${{g}}</li>`).join('');

                    card.innerHTML = `
                        <div class="result-header" onclick="toggleDetails(${{idx}})">
                            <div class="result-title-section">
                                <h4>${{r.candidate_name}}</h4>
                                <p>${{r.email || 'No email'}}</p>
                            </div>
                            <div class="score-circle-container">
                                <div class="score-badge-pills">
                                    <div class="score-pill">Tech: <span>${{r.technical_skills_score}}%</span></div>
                                    <div class="score-pill">Exp: <span>${{r.experience_score}}%</span></div>
                                </div>
                                <div class="score-circle" data-score="${{score}}%" style="--percentage: ${{score * 3.6}}deg"></div>
                            </div>
                        </div>
                        <div class="result-details" id="details-${{idx}}" style="display: none;">
                            <div class="justification">
                                <strong>Assessment:</strong> ${{r.justification}}
                            </div>
                            <div class="pro-con-grid">
                                <div class="pro-con-card strengths-card">
                                    <strong>Strengths & Matches</strong>
                                    <ul class="pro-con-list">${{strengthsList}}</ul>
                                </div>
                                <div class="pro-con-card gaps-card">
                                    <strong>Skills & Background Gaps</strong>
                                    <ul class="pro-con-list">${{gapsList}}</ul>
                                </div>
                            </div>
                        </div>
                    `;
                    container.appendChild(card);
                }});
            }}

            function toggleDetails(idx) {{
                const el = document.getElementById(`details-${{idx}}`);
                if (el.style.display === 'none') {{
                    el.style.display = 'flex';
                }} else {{
                    el.style.display = 'none';
                }}
            }}

            function handleChatKey(event) {{
                if (event.key === 'Enter') {{
                    sendChat();
                }}
            }}

            async function sendChat() {{
                const input = document.getElementById('chatInput');
                const question = input.value.trim();
                if (!question) return;

                appendChatBubble(question, 'user');
                input.value = '';

                const provider = document.getElementById('providerSelect').value;
                const payload = {{ question: question }};
                if (provider) payload.provider = provider;

                const loader = document.getElementById('chatLoader');
                loader.style.display = 'flex';

                try {{
                    const res = await fetch('/api/query', {{
                        method: 'POST',
                        headers: {{ 'Content-Type': 'application/json' }},
                        body: JSON.stringify(payload)
                    }});

                    if (res.ok) {{
                        const data = await res.json();
                        appendChatBubble(data.answer, 'ai', data.sources);
                    }} else {{
                        appendChatBubble("Sorry, I encountered an error answering your question.", 'ai');
                    }}
                }} catch (err) {{
                    appendChatBubble("Failed to connect to assistant.", 'ai');
                }} finally {{
                    loader.style.display = 'none';
                }}
            }}

            function appendChatBubble(text, sender, sources = []) {{
                const messagesDiv = document.getElementById('chatMessages');
                const bubble = document.createElement('div');
                bubble.className = `chat-bubble bubble-${{sender}}`;
                bubble.textContent = text;

                if (sources && sources.length > 0) {{
                    const sourceContainer = document.createElement('div');
                    sourceContainer.style.marginTop = '0.5rem';
                    sources.forEach(s => {{
                        const tag = document.createElement('span');
                        tag.className = 'source-tag';
                        tag.textContent = s;
                        sourceContainer.appendChild(tag);
                    }});
                    bubble.appendChild(sourceContainer);
                }}

                messagesDiv.appendChild(bubble);
                messagesDiv.scrollTop = messagesDiv.scrollHeight;
            }}

            async function clearDatabase() {{
                if (!confirm("Are you sure you want to delete all candidates and clear the index?")) return;
                try {{
                    const res = await fetch('/api/candidates', {{ method: 'DELETE' }});
                    if (res.ok) {{
                        alert("Database wiped successfully.");
                        loadCandidates();
                        document.getElementById('resultsContainer').innerHTML = '';
                        document.getElementById('resultsHeadline').innerHTML = 'Upload resumes and click "Evaluate & Match" to rank candidates.';
                        document.getElementById('chatMessages').innerHTML = `
                            <div class="chat-bubble bubble-ai">
                                Hi! Ask me anything about your uploaded candidates.
                            </div>`;
                    }}
                }} catch (err) {{
                    alert("Wipe operation failed.");
                }}
            }}
        </script>
    </body>
    </html>
    """
    return html_content
