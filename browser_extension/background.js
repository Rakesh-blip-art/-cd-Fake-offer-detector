// Background service worker for Fake Offer Detector
chrome.runtime.onInstalled.addListener(() => {
  console.log('Fake Offer Detector extension installed');
});

// Handle messages from content script
chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  if (request.action === 'detect_offer') {
    // Forward detection request to backend
    fetch('http://localhost:5000/api/predict', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(request.data)
    })
    .then(response => response.json())
    .then(data => {
      sendResponse({ success: true, result: data });
    })
    .catch(error => {
      console.error('Detection error:', error);
      sendResponse({ success: false, error: error.message });
    });
    
    return true; // Keep message channel open for async response
  }
});

// Handle extension icon click
chrome.action.onClicked.addListener((tab) => {
  chrome.tabs.sendMessage(tab.id, { action: 'toggle_detection' });
}); 