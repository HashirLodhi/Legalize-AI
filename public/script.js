const messagesContainer = document.getElementById('messages-container');
const userInput = document.getElementById('user-input');
const sendBtn = document.getElementById('send-btn');
const welcomeScreen = document.getElementById('welcome-screen');
const typingIndicator = document.getElementById('typing-indicator');
const newChatBtn = document.getElementById('new-chat-btn');

let chatHistory = [];

// Auto-resize textarea
userInput.addEventListener('input', () => {
    userInput.style.height = 'auto';
    userInput.style.height = (userInput.scrollHeight) + 'px';
});

// Handle send button click
sendBtn.addEventListener('click', () => {
    handleSendMessage();
});

// Handle enter key in textarea
userInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSendMessage();
    }
});

// Handle new chat
newChatBtn.addEventListener('click', () => {
    chatHistory = [];
    messagesContainer.innerHTML = '';
    welcomeScreen.classList.remove('hidden');
    userInput.value = '';
    userInput.style.height = 'auto';
});

function setQuestion(question) {
    userInput.value = question;
    userInput.style.height = (userInput.scrollHeight) + 'px';
    handleSendMessage();
}

async function handleSendMessage() {
    const message = userInput.value.trim();
    if (!message) return;

    // Hide welcome screen on first message
    welcomeScreen.classList.add('hidden');

    // Add user message to UI
    appendMessage('user', message);
    
    // Clear input
    userInput.value = '';
    userInput.style.height = 'auto';
    
    // Show typing indicator
    showTypingIndicator();

    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                message: message,
                history: chatHistory
            }),
        });

        const data = await response.json();
        
        hideTypingIndicator();

        if (response.ok) {
            appendMessage('ai', data.answer);
            chatHistory.push({ role: 'User', content: message });
            chatHistory.push({ role: 'Assistant', content: data.answer });
        } else {
            appendMessage('ai', '⚠️ Error: ' + (data.detail || 'Failed to get response from AI.'));
        }
    } catch (error) {
        hideTypingIndicator();
        appendMessage('ai', '⚠️ Connection error. Please make sure the backend is running.');
        console.error('Error:', error);
    }
}

function appendMessage(role, content) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message message-${role}`;
    
    // Simple markdown-ish formatting
    let formattedContent = content
        .replace(/\n/g, '<br>')
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\*(.*?)\*/g, '<em>$1</em>');
    
    // Handle Article/Section links or highlights if needed
    formattedContent = formattedContent.replace(/(Article \d+|Section \d+)/gi, '<span style="color: #0ea5e9; font-weight: 600;">$1</span>');

    messageDiv.innerHTML = formattedContent;
    messagesContainer.appendChild(messageDiv);
    
    // Scroll to bottom
    const chatWindow = document.getElementById('chat-window');
    chatWindow.scrollTop = chatWindow.scrollHeight;
}

function showTypingIndicator() {
    typingIndicator.classList.remove('hidden');
    const chatWindow = document.getElementById('chat-window');
    chatWindow.scrollTop = chatWindow.scrollHeight;
}

function hideTypingIndicator() {
    typingIndicator.classList.add('hidden');
}
