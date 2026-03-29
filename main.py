import cv2
#load the pretrained model
model=cv2.CascadeClassifier(cv2.data.haarcascades +'haarcascade_frontalface_default.xml')
#start the webcam
cap=cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()#stop the program
while True:
    #loading the video
    ret, frame= cap.read()
    #video was not read successfully
    if not ret:
        print("video was not read successfully")
        break  
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    #detecting the faces
    faces=model.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5,minSize=(30,30)) 
    #draw a rectangle around the faces
    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)
    #display the frame
    cv2.imshow('Face detection',frame)
    #display the frame until the user presses q
    if cv2.waitKey(1) == ord('q'):
        break
#release the webcam and close the window
cap.release()
cv2.destroyAllWindows()    