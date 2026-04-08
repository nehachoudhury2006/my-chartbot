const messages = document.getElementById("messages");
const topicTitle = document.getElementById("topicTitle");
const form = document.getElementById("chatForm");
const promptInput = document.getElementById("prompt");
const sendBtn = document.getElementById("sendBtn");
const topicButtons = [...document.querySelectorAll(".topic-btn")];

let currentTopic = "General";

function setTopic(topic) {
  currentTopic = topic;
  topicTitle.textContent = topic;
  topicButtons.forEach((btn) => btn.classList.toggle("active", btn.dataset.topic === topic));
  promptInput.focus();
}

function addMessage(role, text) {
  const div = document.createElement("div");
  div.className = `bubble ${role}`;
  div.textContent = text;
  messages.appendChild(div);
  messages.scrollTop = messages.scrollHeight;
}

topicButtons.forEach((btn) => {
  btn.addEventListener("click", () => setTopic(btn.dataset.topic));
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = promptInput.value.trim();
  if (!prompt) {
    return;
  }

  addMessage("user", prompt);
  promptInput.value = "";
  sendBtn.disabled = true;
  sendBtn.textContent = "Thinking";

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic: currentTopic, prompt }),
    });
    const data = await response.json();
    addMessage("bot", data.answer || "No answer returned.");
  } catch (error) {
    addMessage("bot", "The local UI could not reach the model server.");
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = "Send";
    promptInput.focus();
  }
});
