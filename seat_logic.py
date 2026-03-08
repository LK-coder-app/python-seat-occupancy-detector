from utils.overlap import overlap

def check_seat_status(persons, seats):

    occupied = 0
    free = 0

    seat_status = []

    for seat in seats:

        taken = False

        for p in persons:

            if overlap(p, seat):
                taken = True
                break

        if taken:
            seat_status.append("occupied")
            occupied += 1
        else:
            seat_status.append("free")
            free += 1

    return seat_status, occupied, free