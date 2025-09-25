static/script.js

document.addEventListener('DOMContentLoaded', function() {
    const form = document.querySelector('form');
    const notification = document.createElement('div');
    notification.className = 'notification';
    document.body.appendChild(notification); 

    form.addEventListener('submit', function(event) {
        notification.textContent = 'Processing your sentence...';
        notification.classList.add('show');
        notification.style.backgroundColor = '#3182ce';
        notification.style.color = '#ffffff';

        setTimeout(function() {
            notification.classList.remove('show');
            notification.classList.add('hide');
        }, 3000);
    });
});


static/script.js

