// A simple markdown parser to bold, italic, and render newlines properly
function parseMarkdown(text) {
    let html = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/\*(.*?)\*/g, '<em>$1</em>');
    html = html.replace(/\n\n/g, '<br><br>');
    html = html.replace(/\n/g, '<br>');
    return html;
}

const chatForm = document.getElementById('chat-form');
const inputField = document.getElementById('question-input');
const chatHistory = document.getElementById('chat-history');
const sourcesContainer = document.getElementById('sources-container');
const loader = document.getElementById('loader-overlay');
const sendBtn = document.getElementById('send-btn');

const API_URL = 'http://localhost:8000/ask';

function addMessage(text, isUser = false) {
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${isUser ? 'user-message' : 'ai-message'}`;
    
    const avatar = document.createElement('div');
    avatar.className = 'avatar';
    avatar.textContent = isUser ? 'U' : 'AI';

    const content = document.createElement('div');
    content.className = 'content';
    content.innerHTML = isUser ? text : parseMarkdown(text);

    msgDiv.appendChild(avatar);
    msgDiv.appendChild(content);
    chatHistory.appendChild(msgDiv);
    
    // Scroll to bottom
    chatHistory.scrollTop = chatHistory.scrollHeight;
}

function updateSources(sources) {
    sourcesContainer.innerHTML = '';
    
    if (!sources || sources.length === 0) {
        sourcesContainer.innerHTML = '<div class="empty-state">No sources retrieved.</div>';
        return;
    }

    sources.forEach((source, index) => {
        const card = document.createElement('div');
        card.className = 'source-card';
        card.style.animationDelay = `${index * 0.1}s`;

        const meta = document.createElement('div');
        meta.className = 'source-meta';
        meta.innerHTML = `<span>Page: ${source.page}</span><span>Chunk: ${source.chunk_index}</span>`;

        const text = document.createElement('div');
        text.className = 'source-text';
        text.textContent = source.text_preview + '...';

        card.appendChild(meta);
        card.appendChild(text);
        sourcesContainer.appendChild(card);
    });
}

let chatHistoryData = [];

chatForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const question = inputField.value.trim();
    if (!question) return;

    // Add user message
    addMessage(question, true);
    inputField.value = '';
    
    // Disable UI & Show Loader
    loader.classList.remove('hidden');
    sendBtn.disabled = true;

    try {
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ 
                question: question,
                chat_history: chatHistoryData,
                k: 5 
            })
        });

        if (!response.ok) {
            throw new Error(`Server error: ${response.status}`);
        }

        const data = await response.json();
        
        // Hide loader
        loader.classList.add('hidden');
        sendBtn.disabled = false;

        // Save to chat history
        chatHistoryData.push({ role: 'user', content: question });
        chatHistoryData.push({ role: 'assistant', content: data.answer });

        // Add AI response
        addMessage(data.answer, false);
        
        // Update sources panel
        updateSources(data.sources);

    } catch (error) {
        loader.classList.add('hidden');
        sendBtn.disabled = false;
        addMessage(`**Error:** Unable to reach the Neural Core. (${error.message})`, false);
        console.error(error);
    }
});
