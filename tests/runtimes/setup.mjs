/** fitMany's setup module: the worker hands over its own nn and grad, so nothing here names a URL. */
import { register } from './custom.mjs';

export default ({ nn, grad }) => {
  register(nn, grad);
};
