# Door lock/unlock simulation or relay control logic will go here
import time


class DoorController:

    def __init__(self, auto_close_delay=5):

        # Door states
        self.door_open = False

        # Auto close timer
        self.auto_close_delay = auto_close_delay

        self.open_time = None

    # -----------------------------------
    # OPEN DOOR
    # -----------------------------------
    def open_door(self):

        if not self.door_open:

            self.door_open = True

            self.open_time = time.time()

            print("\nDOOR STATUS: OPENED\n")

    # -----------------------------------
    # CLOSE DOOR
    # -----------------------------------
    def close_door(self):

        if self.door_open:

            self.door_open = False

            self.open_time = None

            print("\nDOOR STATUS: LOCKED\n")

    # -----------------------------------
    # AUTO CLOSE SYSTEM
    # -----------------------------------
    def auto_close_check(self):

        if self.door_open:

            current_time = time.time()

            if (
                current_time - self.open_time
                >= self.auto_close_delay
            ):

                self.close_door()

    # -----------------------------------
    # ACCESS CONTROL
    # -----------------------------------
    def process_access(self, access_granted):

        if access_granted:

            self.open_door()

        else:

            self.close_door()

    # -----------------------------------
    # GET CURRENT DOOR STATUS
    # -----------------------------------
    def get_status(self):

        if self.door_open:

            return "OPEN"

        return "LOCKED"