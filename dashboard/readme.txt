1. Install Docker Desktop

https://www.docker.com/products/docker-desktop/

2. Once Docker Desktop is installed, you need to have it open so that you can containerize the dashboard. Docker might ask you to update/install Windows Subsystem for Linux (WSL) allow them to update it.

3. Open Powershell/Command Prompt and navigate to where you placed the dashboard folder i.e.:

cd "C:\Swinburne University\Technology Innovation Research and Project\project\dashboard"

4. Execute this command in the same bash window:

docker build -t dash-dashboard .

5. When the command has finished creating the container, execute this command:

docker run -p 8050:8050 -v ${PWD}:/app dash-dashboard

6. Navigate to this link with your web browser to access the container through the localhost:

http://localhost:8050/