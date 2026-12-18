
import { useState } from 'react';
import loadingSpinnerImage from '../assets/loading-spinner.gif';
import './ChatInput.css';

export function ChatInput({ chatMessages, setChatMessages }) {
  const [inputText, setInputText] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  function saveInputText(event) {
    setInputText(event.target.value);
  }

  async function sendMessage() {
    if (isLoading || inputText.trim() === '') {
      return;
    }

    const message = inputText.trim();
    setIsLoading(true);
    setInputText('');

    // Keep the 10 most recent messages as conversation context.
    // Convert the frontend message format into the format Flask expects.
    const history = chatMessages
      .slice(-10)
      .filter(chatMessage => typeof chatMessage.message === 'string')
      .map(chatMessage => ({
        role: chatMessage.sender === 'user' ? 'user' : 'assistant',
        content: chatMessage.message
      }));

    const newChatMessages = [
      ...chatMessages,
      {
        message,
        sender: 'user',
        id: crypto.randomUUID()
      }
    ];

    setChatMessages([
      ...newChatMessages,
      {
        message: <img src={loadingSpinnerImage} className="loading-spinner" />,
        sender: 'robot',
        id: crypto.randomUUID()
      }
    ]);

    try {
      const apiResponse = await fetch('http://127.0.0.1:5000/chat', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          message,
          history
        })
      });

      const data = await apiResponse.json();

      if (!apiResponse.ok) {
        throw new Error(data.error || 'Unable to get a response from CalmScan.');
      }

      setChatMessages([
        ...newChatMessages,
        {
          message: data.response,
          sender: 'robot',
          id: crypto.randomUUID()
        }
      ]);

    } catch (error) {
      console.error('CalmScan error:', error);

      setChatMessages([
        ...newChatMessages,
        {
          message: 'Sorry, something went wrong. Please try again.',
          sender: 'robot',
          id: crypto.randomUUID()
        }
      ]);

    } finally {
      setIsLoading(false);
    }
  }

  function handleKeyDown(event) {
    if (event.key === 'Enter') {
      sendMessage();
    } else if (event.key === 'Escape') {
      setInputText('');
    }
  }

  return (
    <div className="chat-input-container">
      <input
        placeholder="Send a message to Chatbot"
        size="30"
        onChange={saveInputText}
        value={inputText}
        onKeyDown={handleKeyDown}
        className="chat-input"
      />

      <button
        onClick={sendMessage}
        className="send-button"
        disabled={isLoading}
      >
        Send
      </button>
    </div>
  );
}
