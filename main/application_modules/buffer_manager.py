
class BufferManager:
    
    def __init__(self):
        
        self.buffers = [None, None]
        self.active_index = 0


    def write_data(self, data):
        
        next_index = 1 - self.active_index
        self.buffers[next_index] = data


    def switch(self):
        
        next_index = 1 - self.active_index

        if self.buffers[next_index] is None:
            return False

        self.active_index = next_index
        return True

    def get_active(self):
        
        return self.buffers[self.active_index]