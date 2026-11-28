from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from time import perf_counter

from PIL import UnidentifiedImageError
from PySide6.QtCore import QModelIndex, QThread, Qt, Signal

from auto_captioning.llama_cpp_server import LlamaCppServer, LlamaCppServerError
from models.image_list_model import ImageListModel
from utils.enums import CaptionPosition
from utils.image import Image
from utils.settings import get_tag_separator


def add_caption_to_tags(tags: list[str], caption: str,
                        caption_position: CaptionPosition) -> list[str]:
    if caption_position == CaptionPosition.DO_NOT_ADD or not caption:
        return tags
    tag_separator = get_tag_separator()
    new_tags = caption.split(tag_separator)
    # Make a copy of the tags so that the tags in the image list model are not
    # modified.
    tags = tags.copy()
    if caption_position == CaptionPosition.BEFORE_FIRST_TAG:
        tags[:0] = new_tags
    elif caption_position == CaptionPosition.AFTER_LAST_TAG:
        tags.extend(new_tags)
    elif caption_position == CaptionPosition.OVERWRITE_FIRST_TAG:
        if tags:
            tags[:1] = new_tags
        else:
            tags = new_tags
    elif caption_position == CaptionPosition.OVERWRITE_ALL_TAGS:
        tags = new_tags
    return tags


def format_duration(seconds: float) -> str:
    seconds_per_minute = 60
    seconds_per_hour = 60 * seconds_per_minute
    seconds_per_day = 24 * seconds_per_hour
    if seconds < seconds_per_minute:
        return f'{seconds:.1f} seconds'
    if seconds < seconds_per_hour:
        minutes = seconds / seconds_per_minute
        return f'{minutes:.1f} minutes'
    if seconds < seconds_per_day:
        hours = seconds / seconds_per_hour
        return f'{hours:.1f} hours'
    days = seconds / seconds_per_day
    return f'{days:.1f} days'


class CaptioningThread(QThread):
    text_outputted = Signal(str)
    clear_console_text_edit_requested = Signal()
    # The image index, the caption, and the tags with the caption added. The
    # third parameter must be declared as `list` instead of `list[str]` for it
    # to work.
    caption_generated = Signal(QModelIndex, str, list)
    progress_bar_update_requested = Signal(int)

    def __init__(self, parent, image_list_model: ImageListModel,
                 selected_image_indices: list[QModelIndex],
                 caption_settings: dict, tag_separator: str):
        super().__init__(parent)
        self.image_list_model = image_list_model
        self.selected_image_indices = selected_image_indices
        self.caption_settings = caption_settings
        self.tag_separator = tag_separator
        self.is_error = False
        self.is_canceled = False

    def get_caption_for_image(self, server: LlamaCppServer,
                              image_index: QModelIndex,
                              ) -> tuple[Image, str, str | None, float]:
        """
        Generate the caption for one image. This runs on the captioning thread
        itself, or on a worker thread when several requests are sent in
        parallel. The llama-server batches concurrent requests, which keeps the
        GPU busy while one request is waiting for its next token.
        """
        image: Image = self.image_list_model.data(image_index,
                                                  Qt.ItemDataRole.UserRole)
        image_prompt = server.get_image_prompt(image)
        start_time = perf_counter()
        caption, console_output_caption = server.generate_caption(
            image, image_prompt)
        duration = perf_counter() - start_time
        return image, caption, console_output_caption, duration

    def apply_caption(self, image_index: QModelIndex, image: Image,
                      caption: str,
                      console_output_caption: str | None, duration: float,
                      caption_position: CaptionPosition):
        """Add a generated caption to the tags of its image and report it."""
        tags = add_caption_to_tags(image.tags, caption, caption_position)
        self.caption_generated.emit(image_index, caption, tags)
        if console_output_caption is None:
            console_output_caption = caption
        print(f'{image.path.name} ({duration:.1f} s):\n'
              f'{console_output_caption}')

    def caption_images_sequentially(self, server: LlamaCppServer,
                                    are_multiple_images_selected: bool,
                                    caption_position: CaptionPosition):
        for i, image_index in enumerate(self.selected_image_indices):
            if self.is_canceled:
                print('Canceled captioning.')
                return
            try:
                image, caption, console_output_caption, duration = (
                    self.get_caption_for_image(server, image_index))
            except UnidentifiedImageError:
                skipped_image: Image = self.image_list_model.data(
                    image_index, Qt.ItemDataRole.UserRole)
                print(f'Skipping {skipped_image.path.name} because its file '
                      'format is not supported or it is a corrupted image.')
                continue
            self.apply_caption(image_index, image, caption,
                               console_output_caption, duration,
                               caption_position)
            if are_multiple_images_selected:
                self.progress_bar_update_requested.emit(i + 1)
            if i == 0 and not are_multiple_images_selected:
                self.clear_console_text_edit_requested.emit()

    def caption_images_in_parallel(self, server: LlamaCppServer,
                                   are_multiple_images_selected: bool,
                                   caption_position: CaptionPosition):
        """
        Caption several images at once. llama-server handles the requests with
        continuous batching, so the GPU throughput is shared between them
        instead of being limited by the latency of a single sequence.
        """
        parallel_request_count = min(server.parallel_requests,
                                     len(self.selected_image_indices))
        if parallel_request_count > 1:
            print(f'Sending {parallel_request_count} captioning requests in '
                  f'parallel.')
        executor = ThreadPoolExecutor(max_workers=parallel_request_count)
        completed_image_count = 0
        try:
            futures = {
                executor.submit(self.get_caption_for_image, server,
                                image_index): image_index
                for image_index in self.selected_image_indices
            }
            for future in as_completed(futures):
                image_index = futures[future]
                if self.is_canceled:
                    print('Canceled captioning.')
                    return
                try:
                    image, caption, console_output_caption, duration = (
                        future.result())
                except UnidentifiedImageError:
                    skipped_image: Image = self.image_list_model.data(
                        image_index, Qt.ItemDataRole.UserRole)
                    print(f'Skipping {skipped_image.path.name} because its '
                          'file format is not supported or it is a corrupted '
                          'image.')
                    completed_image_count += 1
                    if are_multiple_images_selected:
                        self.progress_bar_update_requested.emit(
                            completed_image_count)
                    continue
                self.apply_caption(image_index, image, caption,
                                   console_output_caption, duration,
                                   caption_position)
                completed_image_count += 1
                if are_multiple_images_selected:
                    self.progress_bar_update_requested.emit(
                        completed_image_count)
        finally:
            # Do not wait for requests that are still in flight, so that
            # canceling captioning is not blocked by them.
            executor.shutdown(wait=False, cancel_futures=True)

    def run_captioning(self):
        server = LlamaCppServer(
            self.caption_settings, should_cancel=lambda: self.is_canceled)
        error_message = server.get_error_message()
        if error_message:
            self.is_error = True
            self.clear_console_text_edit_requested.emit()
            print(error_message)
            return
        try:
            # The llama.cpp server is only started when captioning actually
            # begins, and it is terminated as soon as captioning ends so that
            # the VRAM it occupies is freed.
            server.start()
            if self.is_canceled:
                print('Canceled captioning.')
                return
            self.clear_console_text_edit_requested.emit()
            selected_image_count = len(self.selected_image_indices)
            are_multiple_images_selected = selected_image_count > 1
            captioning_start_datetime = datetime.now()
            captioning_message = server.get_captioning_message(
                are_multiple_images_selected, captioning_start_datetime)
            print(captioning_message)
            caption_position = self.caption_settings['caption_position']
            if server.parallel_requests > 1 and are_multiple_images_selected:
                self.caption_images_in_parallel(
                    server, are_multiple_images_selected, caption_position)
            else:
                self.caption_images_sequentially(
                    server, are_multiple_images_selected, caption_position)
            if self.is_canceled:
                return
            if are_multiple_images_selected:
                captioning_end_datetime = datetime.now()
                total_captioning_duration = ((captioning_end_datetime
                                              - captioning_start_datetime)
                                             .total_seconds())
                average_captioning_duration = (total_captioning_duration /
                                               selected_image_count)
                print(f'Finished captioning {selected_image_count} images in '
                      f'{format_duration(total_captioning_duration)} '
                      f'({average_captioning_duration:.1f} s/image) at '
                      f'{captioning_end_datetime.strftime("%Y-%m-%d %H:%M:%S")}.')
        except LlamaCppServerError as error:
            if self.is_canceled:
                print('Canceled captioning.')
            else:
                self.is_error = True
                print(str(error))
        finally:
            server.stop()
            if not self.is_canceled:
                print('The llama.cpp server was stopped and its VRAM was '
                      'released.')

    def run(self):
        try:
            self.run_captioning()
        except Exception as exception:
            self.is_error = True
            # Show the error message in the console text edit.
            raise exception

    def write(self, text: str):
        self.text_outputted.emit(text)
