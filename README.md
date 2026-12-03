# DeskMate – AI-Powered Operations Assistant

**DeskMate** is an AI-powered operations assistant designed to simplify daily productivity and operational management. It helps users manage tasks, track budgets and expenses, organize schedules, and interact with an intelligent assistant through a user-friendly interface.

## 👥 Team Members

This project is developed collaboratively by the following four members:

| Member | Name | Registration Number | Module |
|---|---|---|---|
| 1 | Hansraj | 20255038 | AI Agent and Gemini Integration |
| 2 | Piyush Chothani | 20255060 | Database and Task Management |
| 3 | Jatin Kumawat | 20255043 | Budget and Schedule Management |
| 4 | Aayush Gopalka | 20255001 | Frontend and Application State |

### Responsibilities

- **Hansraj:** Gemini API integration, AI planning, function calling and execution.
- **Piyush Chothani:** SQLite database, data models and task operations.
- **Jatin Kumawat:** Budget tracking, expense management, scheduling and validation.
- **Aayush Gopalka:** Streamlit interface, dashboard, state management and approval workflow.

All members contribute to project integration, testing and overall development.

## 🚀 Features

- **Task Management:** Create, view and update tasks.
- **Budget Management:** Set budgets, record expenses and monitor remaining balances.
- **Schedule Management:** Organize activities and manage schedules.
- **Schedule Conflict Detection:** Identify overlapping scheduled activities.
- **AI-Powered Assistant:** Interact with the application using Google Gemini.
- **Function Calling:** Allow the AI assistant to interact with application tools.
- **Approval Workflow:** Review, approve or reject operations before execution.
- **Execution History:** View records of previously processed operations.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | User interface |
| Google Gemini API | AI integration and function calling |
| SQLite | Database management |
| pytest | Automated testing |

## 📁 Project Structure

```text
DeskMate/
│
├── agent/
│   ├── __init__.py
│   ├── executor.py
│   ├── gemini_client.py
│   ├── planner.py
│   └── test_gemini.py
│
├── database/
│   ├── __init__.py
│   ├── db.py
│   └── models.py
│
├── state/
│   ├── __init__.py
│   └── state_manager.py
│
├── tools/
│   ├── __init__.py
│   ├── budget_tool.py
│   ├── schedule_tool.py
│   └── task_tool.py
│
├── utils/
│   ├── __init__.py
│   └── validators.py
│
├── tests/
│   ├── __init__.py
│   ├── test_agent.py
│   ├── test_approval_workflow.py
│   ├── test_database_migration.py
│   ├── test_gemini_fallback.py
│   └── test_tools.py
│
├── app.py
├── check_models.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd DeskMate
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## 🔑 Environment Configuration

Create a `.env` file in the root directory of the project.

Use `.env.example` as a reference and configure your Gemini API credentials:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Replace `your_api_key_here` with your own Gemini API key.

**Security:** Never upload your actual `.env` file or API key to GitHub.

## ▶️ Running the Application

Run the following command from the project directory:

```bash
streamlit run app.py
```

The application will open in your browser using the local Streamlit address.

## 🧪 Running Tests

To execute the automated test suite:

```bash
python -m pytest tests/ -v
```

## 🎯 Project Objective

The objective of DeskMate is to build an integrated AI-powered workspace that simplifies everyday operational activities through intelligent assistance, structured workflows and centralized management.

---

**DeskMate – Making Everyday Operations Smarter.**
