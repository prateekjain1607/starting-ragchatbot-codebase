// API base URL - use relative path to work from any host
const API_URL = '/api';

// Global state
let currentSessionId = null;
// Bumped on every "New Chat" so replies to requests from an older chat are dropped
let chatEpoch = 0;

// DOM elements
let chatMessages, chatInput, sendButton, newChatButton, totalCourses, courseTitles;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    // Get DOM elements after page loads
    chatMessages = document.getElementById('chatMessages');
    chatInput = document.getElementById('chatInput');
    sendButton = document.getElementById('sendButton');
    newChatButton = document.getElementById('newChatButton');
    totalCourses = document.getElementById('totalCourses');
    courseTitles = document.getElementById('courseTitles');
    
    setupEventListeners();
    createNewSession();
    loadCourseStats();
});

// Event Listeners
function setupEventListeners() {
    // Chat functionality
    sendButton.addEventListener('click', sendMessage);
    chatInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') sendMessage();
    });

    // New chat
    newChatButton.addEventListener('click', startNewChat);

    // Suggested questions
    document.querySelectorAll('.suggested-item').forEach(button => {
        button.addEventListener('click', (e) => {
            const question = e.target.getAttribute('data-question');
            chatInput.value = question;
            sendMessage();
        });
    });
}


// Chat Functions
async function sendMessage() {
    const query = chatInput.value.trim();
    if (!query) return;

    // Disable input
    chatInput.value = '';
    chatInput.disabled = true;
    sendButton.disabled = true;

    // Add user message
    addMessage(query, 'user');

    // Add loading message - create a unique container for it
    const loadingMessage = createLoadingMessage();
    chatMessages.appendChild(loadingMessage);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    const epoch = chatEpoch;
    try {
        const response = await fetch(`${API_URL}/query`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                query: query,
                session_id: currentSessionId
            })
        });

        if (!response.ok) throw new Error('Query failed');

        const data = await response.json();

        // User started a new chat while this was loading: discard the reply
        if (epoch !== chatEpoch) return;

        // Update session ID if new
        if (!currentSessionId) {
            currentSessionId = data.session_id;
        }

        // Replace loading message with response
        loadingMessage.remove();
        addMessage(data.answer, 'assistant', data.sources);

    } catch (error) {
        if (epoch !== chatEpoch) return;
        // Replace loading message with error
        loadingMessage.remove();
        addMessage(`Error: ${error.message}`, 'assistant');
    } finally {
        // A stale request must not re-enable input while a newer one is pending
        if (epoch !== chatEpoch) return;
        chatInput.disabled = false;
        sendButton.disabled = false;
        chatInput.focus();
    }
}

function createLoadingMessage() {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message assistant';
    messageDiv.innerHTML = `
        <div class="message-content">
            <div class="loading">
                <span></span>
                <span></span>
                <span></span>
            </div>
        </div>
    `;
    return messageDiv;
}

function addMessage(content, type, sources = null, isWelcome = false) {
    const messageId = Date.now();
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${type}${isWelcome ? ' welcome-message' : ''}`;
    messageDiv.id = `message-${messageId}`;
    
    // Convert markdown to HTML for assistant messages
    const displayContent = type === 'assistant' ? marked.parse(content) : escapeHtml(content);
    
    let html = `<div class="message-content">${displayContent}</div>`;

    if (sources && sources.length > 0) {
        html += renderSources(sources);
    }

    messageDiv.innerHTML = html;
    if (sources && sources.length > 0) {
        linkCitations(messageDiv.querySelector('.message-content'), sources);
    }
    chatMessages.appendChild(messageDiv);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    
    return messageId;
}

// Escape text for use inside a double-quoted HTML attribute
function escapeAttr(text) {
    return escapeHtml(String(text)).replace(/"/g, '&quot;');
}

// Only allow http(s) links from the API into href attributes
function safeUrl(url) {
    return typeof url === 'string' && /^https?:\/\//i.test(url) ? url : null;
}

const EXTERNAL_ICON = `<svg class="source-icon" viewBox="0 0 24 24" width="14" height="14" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>`;

// One numbered card; the lesson (what differs between sources) is the main line
function renderSourceCard(source, number) {
    const url = safeUrl(source.url);
    const hasLesson = source.lesson !== null && source.lesson !== undefined;
    const title = hasLesson
        ? (source.lesson_title || `Lesson ${source.lesson}`)
        : 'Course overview';
    const meta = hasLesson ? `Lesson ${source.lesson}` : 'Course';
    const body = `
        <span class="source-num">${number}</span>
        <span class="source-text">
            <span class="source-title">${escapeHtml(String(title))}</span>
            <span class="source-meta">${escapeHtml(meta)}</span>
        </span>
        ${url ? EXTERNAL_ICON : ''}`;
    return url
        ? `<li><a class="source-card" href="${escapeAttr(url)}" target="_blank" rel="noopener noreferrer" title="Open ${escapeAttr(source.label)}">${body}</a></li>`
        : `<li><span class="source-card source-card--nolink" title="${escapeAttr(source.label)}">${body}</span></li>`;
}

// Source cards grouped under their course; card number = citation number
function renderSources(sources) {
    const groups = new Map();
    sources.forEach((source, index) => {
        const course = source.course || source.label;
        if (!groups.has(course)) groups.set(course, []);
        groups.get(course).push({ source, number: index + 1 });
    });

    const groupsHtml = [...groups.entries()].map(([course, items]) => `
        <div class="source-group">
            <div class="source-group-title">${escapeHtml(course)}</div>
            <ol class="sources-list">
                ${items.map(({ source, number }) => renderSourceCard(source, number)).join('')}
            </ol>
        </div>
    `).join('');

    return `
        <details class="sources-collapsible">
            <summary class="sources-header">Sources <span class="sources-count">${sources.length}</span></summary>
            ${groupsHtml}
        </details>
    `;
}

// Citation markers: [1], plus the full-width 【1】 / 【1†source】 style some models emit
const CITATION_TEST = /\[\d+\]|【\d+[^】]*】/;
const CITATION_SPLIT = /(\[\d+\]|【\d+[^】]*】)/;
const CITATION_MATCH = /^(?:\[(\d+)\]|【(\d+)[^】]*】)$/;

// Turn citation markers in the answer into superscript links to source n (skips code blocks)
function linkCitations(container, sources) {
    const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT, {
        acceptNode: (node) => node.parentElement.closest('code, pre')
            ? NodeFilter.FILTER_REJECT
            : NodeFilter.FILTER_ACCEPT
    });
    const textNodes = [];
    while (walker.nextNode()) {
        if (CITATION_TEST.test(walker.currentNode.nodeValue)) textNodes.push(walker.currentNode);
    }

    textNodes.forEach((node) => {
        const fragment = document.createDocumentFragment();
        const parts = node.nodeValue.split(CITATION_SPLIT);
        parts.forEach((part) => {
            const match = part.match(CITATION_MATCH);
            const number = match ? (match[1] || match[2]) : null;
            const source = number ? sources[parseInt(number, 10) - 1] : null;
            if (!source) {
                fragment.appendChild(document.createTextNode(part));
                return;
            }
            const url = safeUrl(source.url);
            const cite = document.createElement(url ? 'a' : 'span');
            cite.className = 'citation';
            cite.textContent = number;
            cite.title = source.label;
            if (url) {
                cite.href = url;
                cite.target = '_blank';
                cite.rel = 'noopener noreferrer';
            }
            const sup = document.createElement('sup');
            sup.appendChild(cite);
            fragment.appendChild(sup);
        });
        node.parentNode.replaceChild(fragment, node);
    });
}

// Helper function to escape HTML for user messages
function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Removed removeMessage function - no longer needed since we handle loading differently

// "+ New Chat": reset the UI immediately, then drop the old session on the backend
function startNewChat() {
    const oldSessionId = currentSessionId;
    chatEpoch++;
    createNewSession();

    chatInput.value = '';
    chatInput.disabled = false;
    sendButton.disabled = false;
    chatInput.focus();

    if (oldSessionId) {
        fetch(`${API_URL}/session/${encodeURIComponent(oldSessionId)}`, { method: 'DELETE' })
            .catch((error) => console.error('Failed to delete session:', error));
    }
}

async function createNewSession() {
    currentSessionId = null;
    chatMessages.innerHTML = '';
    addMessage('Welcome to the Course Materials Assistant! I can help you with questions about courses, lessons and specific content. What would you like to know?', 'assistant', null, true);
}

// Load course statistics
async function loadCourseStats() {
    try {
        console.log('Loading course stats...');
        const response = await fetch(`${API_URL}/courses`);
        if (!response.ok) throw new Error('Failed to load course stats');
        
        const data = await response.json();
        console.log('Course data received:', data);
        
        // Update stats in UI
        if (totalCourses) {
            totalCourses.textContent = data.total_courses;
        }
        
        // Update course titles
        if (courseTitles) {
            if (data.course_titles && data.course_titles.length > 0) {
                courseTitles.innerHTML = data.course_titles
                    .map(title => `<div class="course-title-item">${title}</div>`)
                    .join('');
            } else {
                courseTitles.innerHTML = '<span class="no-courses">No courses available</span>';
            }
        }
        
    } catch (error) {
        console.error('Error loading course stats:', error);
        // Set default values on error
        if (totalCourses) {
            totalCourses.textContent = '0';
        }
        if (courseTitles) {
            courseTitles.innerHTML = '<span class="error">Failed to load courses</span>';
        }
    }
}