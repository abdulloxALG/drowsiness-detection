import cv2
import time

kamera = cv2.VideoCapture(0)

koz_namuna = None
koz_start = None
kalibrlash = time.time() + 3

while True:

    bor, kadr = kamera.read()

    if not bor:
        break

    kadr = cv2.flip(kadr, 1)

    gray = cv2.cvtColor(
        kadr, cv2.COLOR_BGR2GRAY
    )

    h, w = gray.shape

    koz = gray[
        int(h * 0.25):int(h * 0.45),
        int(w * 0.25):int(w * 0.75)
    ]

    koz = cv2.resize(koz, (200, 60))

    holat = "NORMAL"
    rang = (0, 255, 0)

    farq = koz.copy()

    if time.time() < kalibrlash:

        if koz_namuna is None:
            koz_namuna = koz.copy()

        else:
            yangi_namuna = cv2.addWeighted(
                koz_namuna, 0.9,
                koz, 0.1,
                0
            )

            koz_namuna = yangi_namuna

        holat = "CALIBRATING"

    else:

        if koz_namuna is not None:

            farq = cv2.absdiff(
                koz_namuna, koz
            )

            _, mask = cv2.threshold(
                farq, 25, 255,
                cv2.THRESH_BINARY
            )

            oq = cv2.countNonZero(mask)

            if oq > 1800:

                if koz_start is None:
                    koz_start = time.time()

                if time.time() - koz_start >= 2:
                    holat = "DROWSINESS WARNING!"
                    rang = (0, 0, 255)

            else:
                koz_start = None

            cv2.putText(
                kadr, "Difference: " + str(oq),
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 0), 2
            )

    cv2.putText(
        kadr, holat,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8, rang, 2
    )

    cv2.imshow(
        "Driver Drowsiness Detection", kadr
    )

    cv2.imshow("Eye Difference", farq)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

kamera.release()
cv2.destroyAllWindows()