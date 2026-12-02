"""Curated skill dictionary: canonical name -> aliases, related skills, learning topics.

Extend this file to grow the taxonomy (future scope: map to ESCO).
"""

SKILLS = {}


def _add(name, cat, aliases, learn, related=()):
    SKILLS[name] = {"category": cat, "aliases": list(aliases), "learn": list(learn), "related": list(related)}


# ---------------- Programming & web ----------------
_add("Python", "Programming", ["python3"],
     ["Python fundamentals: data types, functions, OOP", "File handling, virtual environments, pip", "Solve easy-medium problems on HackerRank/LeetCode"])
_add("Java", "Programming", [],
     ["Core Java and OOP", "Collections framework and exception handling", "Build a small Spring Boot REST service"], ["OOP"])
_add("JavaScript", "Programming", ["js", "ecmascript", "es6"],
     ["Modern JavaScript (ES6+): closures, promises, async/await", "DOM manipulation and events", "Build 2-3 small interactive pages"], ["TypeScript", "React", "Node.js"])
_add("TypeScript", "Programming", ["ts"],
     ["TypeScript basics: types, interfaces, generics", "Migrate a small JavaScript project to TypeScript"], ["JavaScript"])
_add("C++", "Programming", ["cpp"],
     ["C++ syntax, pointers and memory", "STL containers and algorithms", "Practice data-structure problems in C++"], ["Data Structures", "OOP"])
_add("C#", "Programming", ["csharp"],
     ["C# fundamentals and .NET basics", "Build a console or ASP.NET sample app"], ["OOP"])
_add("R", "Programming", ["r programming", "r language", "rstudio"],
     ["R basics and tidyverse", "ggplot2 for visualisation"], ["Statistics"])
_add("SQL", "Databases", ["structured query language"],
     ["SELECT, WHERE, GROUP BY, HAVING", "Joins and subqueries", "Window functions; practise on LeetCode SQL / Mode tutorials"], ["MySQL", "PostgreSQL"])
_add("HTML", "Web", ["html5"], ["Semantic HTML5 and forms", "Accessibility basics"])
_add("CSS", "Web", ["css3"], ["Flexbox and Grid", "Responsive design with media queries"])
_add("Bash", "Tools", ["shell scripting", "shell script"],
     ["Shell basics: pipes, grep, awk, sed", "Write a small automation script"], ["Linux"])

# ---------------- Data, ML & AI concepts ----------------
_add("Machine Learning", "Data & AI", ["ml", "machine-learning"],
     ["Supervised vs unsupervised learning", "Regression, classification, clustering with scikit-learn", "Train/test split, overfitting, metrics", "Complete 1-2 Kaggle starter projects"],
     ["Deep Learning", "scikit-learn", "TensorFlow", "PyTorch", "Keras", "NLP", "Computer Vision", "Feature Engineering", "Model Evaluation"])
_add("Deep Learning", "Data & AI", ["neural networks", "neural network", "cnn", "rnn", "lstm"],
     ["Neural network basics and backpropagation", "CNNs and RNNs using Keras or PyTorch", "Train a small image or text classifier"], ["TensorFlow", "PyTorch", "Keras"])
_add("NLP", "Data & AI", ["natural language processing", "text mining"],
     ["Tokenisation, TF-IDF, embeddings", "Text classification with spaCy or scikit-learn", "Intro to transformers (Hugging Face course)"], ["spaCy", "Hugging Face", "LLMs"])
_add("Computer Vision", "Data & AI", ["image processing", "image classification", "object detection"],
     ["Image basics with OpenCV", "CNN-based image classification"], ["OpenCV"])
_add("Data Analysis", "Data & AI", ["data analytics", "exploratory data analysis", "eda"],
     ["Pandas for cleaning and aggregation", "Exploratory data analysis workflow", "Summarise a public dataset into a short report"],
     ["Pandas", "Excel", "Power BI", "Tableau", "SQL", "Data Visualization", "Statistics"])
_add("Data Visualization", "Data & AI", ["data visualisation", "data viz"],
     ["Matplotlib/Seaborn charts", "Choosing the right chart type", "Build a dashboard in Power BI or Tableau"], ["Matplotlib", "Seaborn", "Power BI", "Tableau"])
_add("Statistics", "Data & AI", ["statistical analysis", "probability"],
     ["Descriptive statistics and distributions", "Hypothesis testing and confidence intervals"], [])
_add("Feature Engineering", "Data & AI", [],
     ["Encoding, scaling, missing-value handling", "Feature selection techniques"], ["scikit-learn"])
_add("Model Evaluation", "Data & AI", ["cross-validation", "cross validation", "hyperparameter tuning"],
     ["Precision, recall, F1, ROC-AUC", "Cross-validation and grid search"], ["scikit-learn"])
_add("LLMs", "Data & AI", ["large language models", "large language model", "llm"],
     ["How LLMs work (tokens, attention, context windows)", "Prompting and API usage", "Build a small RAG demo"], ["Generative AI", "Hugging Face", "NLP"])
_add("Generative AI", "Data & AI", ["genai", "gen ai", "generative ai", "prompt engineering"],
     ["Generative AI fundamentals", "Prompt-engineering patterns", "Build a small generative app"], ["LLMs"])

# ---------------- Libraries & frameworks ----------------
_add("Pandas", "Libraries", [], ["DataFrame basics, merge, groupby", "Data cleaning with Pandas"], ["NumPy"])
_add("NumPy", "Libraries", [], ["ndarrays, broadcasting, vectorisation"], ["Pandas"])
_add("scikit-learn", "Libraries", ["sklearn", "scikit learn", "scikitlearn"],
     ["scikit-learn pipelines and estimators", "Train and evaluate a classifier/regressor"], ["Machine Learning"])
_add("TensorFlow", "Libraries", [], ["TensorFlow/Keras tutorials", "Train and save a small model"], ["Keras", "Deep Learning", "PyTorch"])
_add("PyTorch", "Libraries", ["torch"], ["PyTorch tensors and autograd", "Write a training loop"], ["TensorFlow", "Deep Learning", "Keras"])
_add("Keras", "Libraries", [], ["Keras Sequential/Functional API"], ["TensorFlow", "Deep Learning"])
_add("spaCy", "Libraries", [], ["spaCy pipelines, matchers, NER"], ["NLP"])
_add("Matplotlib", "Libraries", [], ["Line/bar/scatter plots with Matplotlib"], ["Seaborn", "Data Visualization"])
_add("Seaborn", "Libraries", [], ["Statistical plots with Seaborn"], ["Matplotlib", "Data Visualization"])
_add("OpenCV", "Libraries", ["cv2"], ["OpenCV image operations"], ["Computer Vision"])
_add("Hugging Face", "Libraries", ["huggingface"], ["Hugging Face NLP course", "Fine-tune a small transformer"], ["NLP", "LLMs"])
_add("Streamlit", "Libraries", [], ["Streamlit widgets and layout", "Deploy a Streamlit app"], ["Flask"])
_add("Flask", "Libraries", [], ["Flask routes and templates", "Build a small REST API"], ["Django", "FastAPI"])
_add("Django", "Libraries", [], ["Django models, views, templates"], ["Flask", "FastAPI"])
_add("FastAPI", "Libraries", [], ["FastAPI path operations and Pydantic"], ["Flask", "Django"])
_add("React", "Web", ["reactjs", "react.js"], ["Components, props, state", "Hooks (useState/useEffect)", "Build a small CRUD app"], ["JavaScript", "TypeScript"])
_add("Node.js", "Web", ["nodejs", "node js", "express.js", "expressjs"], ["Node.js basics and npm", "Build a REST API with Express"], ["JavaScript"])
_add("Selenium", "Testing", [], ["Selenium WebDriver basics"], ["Software Testing"])
_add("Pytest", "Testing", [], ["Write and run unit tests with pytest"], ["Software Testing", "Python"])

# ---------------- Tools & platforms ----------------
_add("Git", "Tools", ["github", "gitlab", "version control"],
     ["Git basics: commit, branch, merge", "GitHub pull-request workflow"])
_add("Docker", "Tools", ["containerization"], ["Docker images and containers", "Write a Dockerfile for a small app"], ["Kubernetes"])
_add("Kubernetes", "Tools", ["k8s"], ["Pods, deployments, services (minikube)"], ["Docker"])
_add("Linux", "Tools", ["ubuntu", "unix"], ["Linux command line and file permissions"], ["Bash"])
_add("AWS", "Cloud", ["amazon web services", "ec2"], ["AWS Cloud Practitioner basics", "Host a small app on EC2/S3"], ["Azure", "GCP"])
_add("Azure", "Cloud", ["microsoft azure"], ["Azure fundamentals (AZ-900)"], ["AWS", "GCP"])
_add("GCP", "Cloud", ["google cloud", "google cloud platform"], ["Google Cloud fundamentals"], ["AWS", "Azure"])
_add("Power BI", "Tools", ["powerbi", "power-bi"], ["Power BI Desktop basics", "Build a dashboard with DAX measures"], ["Tableau", "Data Visualization", "Excel"])
_add("Tableau", "Tools", [], ["Tableau Public tutorials", "Build and publish a dashboard"], ["Power BI", "Data Visualization"])
_add("Excel", "Tools", ["microsoft excel", "ms excel", "spreadsheets"], ["Formulas, pivot tables, lookups"], ["Data Analysis"])
_add("Jupyter", "Tools", ["jupyter notebook", "jupyter notebooks", "google colab", "colab"], ["Jupyter notebook workflow"], ["Python"])
_add("Jira", "Tools", [], ["Jira boards and tickets"], ["Agile"])
_add("REST APIs", "Web", ["rest api", "restful api", "restful apis", "restful services"],
     ["HTTP methods, status codes, JSON", "Build and consume a REST API"], ["Flask", "Django", "FastAPI", "Node.js"])
_add("MySQL", "Databases", [], ["MySQL setup and queries"], ["SQL"])
_add("PostgreSQL", "Databases", ["postgres"], ["PostgreSQL basics and indexes"], ["SQL"])
_add("MongoDB", "Databases", ["mongo db"], ["Documents and collections", "CRUD with PyMongo or Mongoose"])
_add("CI/CD", "Tools", ["continuous integration", "github actions", "jenkins"], ["GitHub Actions workflow for tests"], ["Git"])
_add("Agile", "Practices", ["scrum", "kanban"], ["Scrum roles, sprints, stand-ups"], ["Jira"])
_add("Data Structures", "Fundamentals", ["data structures and algorithms", "dsa"],
     ["Arrays, linked lists, stacks, queues", "Trees, graphs, hashing", "Sorting/searching and Big-O"], ["C++", "Java"])
_add("OOP", "Fundamentals", ["object-oriented programming", "object oriented programming", "object-oriented"],
     ["Classes, inheritance, polymorphism, encapsulation"], ["Java", "C++", "Python"])
_add("Software Testing", "Practices", ["unit testing", "test automation", "qa", "quality assurance", "manual testing"],
     ["Test design and test cases", "Unit testing and automation basics"], ["Selenium", "Pytest"])

# ---------------- Soft skills ----------------
_add("Communication", "Soft skills", ["communication skills", "verbal communication", "written communication"],
     ["Structured written updates and documentation", "Present a project in 5 minutes"])
_add("Teamwork", "Soft skills", ["team work", "collaboration", "team player", "collaborative"],
     ["Collaborate via Git/GitHub on a group project", "Describe your role in a team outcome (STAR format)"])
_add("Problem Solving", "Soft skills", ["problem-solving", "analytical thinking", "analytical skills"],
     ["Break problems into steps", "Practise coding or case problems and write up your approach"])
_add("Leadership", "Soft skills", ["leadership skills", "team leadership"],
     ["Lead a club/project task and document outcomes"])
_add("Time Management", "Soft skills", ["time-management"], ["Planning with milestones and deadlines"])
